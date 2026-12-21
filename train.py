import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass

import torch

from data import get_data
from model import Transformer
from orthograd import OrthoGrad


@dataclass
class Config:
    weight_decay: float = 1.0
    seed: int = 0              
    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.99        
    adam_eps: float = 1e-25   
    train_frac: float = 0.4
    max_steps: int = 10_000    
    eval_every: int = 10       
    threshold: float = 0.99    
    patience: int = 1_000      
    d_model: int = 64
    n_heads: int = 4
    d_mlp: int = 256


def run_name(cfg):
    return f"wd{cfg.weight_decay:g}_seed{cfg.seed}"


def accuracy(logits, labels):
    return (logits.argmax(dim=-1) == labels).float().mean().item()


def collapse_fraction(logits, labels):
    # share of examples whose correct-answer probability rounds to exactly 1.0 in
    # float32. those examples give a gradient of exactly 0: softmax collapse.
    probs = logits.softmax(dim=-1)
    return (probs.gather(1, labels[:, None]) == 1.0).float().mean().item()


def grad_weight_cosine(params):
    # how much the raw gradient (before OrthoGrad) points along the weights, over all
    # weights at once. > 0: the update shrinks the weights; < 0: it grows them.
    w = torch.cat([p.detach().view(-1) for p in params])
    g = torch.cat([p.grad.view(-1) for p in params])
    return (torch.dot(w, g) / (w.norm() * g.norm())).item()


def train(cfg, out_dir="results", verbose=True):
    torch.set_num_threads(1)
    (x_tr, y_tr), (x_te, y_te) = get_data(cfg.train_frac, cfg.seed)
    torch.manual_seed(cfg.seed)
    model = Transformer(cfg.d_model, cfg.n_heads, cfg.d_mlp)
    params = list(model.parameters())
    opt = OrthoGrad(params, torch.optim.AdamW, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
                    eps=cfg.adam_eps, weight_decay=cfg.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()

    history = []
    step_train = step_test = None  # first eval step where train or test acc >= threshold
    held_since = None              # step since which test acc has stayed >= threshold
    status = None
    t0 = time.perf_counter()

    for step in range(cfg.max_steps + 1):
        # one full-batch training step: every training pair at once
        opt.zero_grad(set_to_none=True)
        logits = model(x_tr)
        loss = loss_fn(logits, y_tr)
        loss.backward()

        if step % cfg.eval_every == 0:
            # all numbers below describe the weights after `step` updates
            with torch.no_grad():
                test_logits = model(x_te)
                row = dict(
                    step=step,
                    train_loss=loss.item(),
                    train_acc=accuracy(logits, y_tr),
                    test_loss=loss_fn(test_logits, y_te).item(),
                    test_acc=accuracy(test_logits, y_te),
                    weight_norm=math.sqrt(sum((p.detach() ** 2).sum().item() for p in params)),
                    collapse_frac=collapse_fraction(logits.detach(), y_tr),
                    grad_cosine=grad_weight_cosine(params),
                )
            history.append(row)

            if not math.isfinite(row["train_loss"]):
                status = "diverged"
                break
            if step_train is None and row["train_acc"] >= cfg.threshold:
                step_train = step
            if row["test_acc"] >= cfg.threshold:
                if step_test is None:
                    step_test = step
                if held_since is None:
                    held_since = step
                if step - held_since >= cfg.patience:
                    status = "grokked"
                    break
            else:
                held_since = None

            if verbose and step % 1000 == 0:
                print(f"step {step:6d}  train {row['train_acc']:.3f}  test {row['test_acc']:.3f}  "
                      f"norm {row['weight_norm']:6.2f}  cos {row['grad_cosine']:+.3f}  "
                      f"collapse {row['collapse_frac']:.3f}")

        if step < cfg.max_steps:
            opt.step()

    if status is None:  # hit the step cap
        if step_train is None:
            status = "never_fit"
        elif step_test is None:
            status = "memorized_only"
        else:
            status = "unstable"  # reached the test threshold but didn't stay there

    result = dict(
        name=run_name(cfg),
        config=asdict(cfg),
        status=status,
        step_train=step_train,
        step_test=step_test,
        delay=(step_test - step_train) if (step_train is not None and step_test is not None) else None,
        seconds=round(time.perf_counter() - t0, 1),
        history=history,
    )

    # write to a temp file, then rename: a crash never leaves a half-written result
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, run_name(cfg) + ".json")
    with open(path + ".tmp", "w") as f:
        json.dump(result, f)
    os.replace(path + ".tmp", path)

    if verbose:
        print(f"{result['name']}: {status}, train@{step_train}, test@{step_test}, "
              f"delay {result['delay']}, {result['seconds']} s -> {path}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="One OrthoGrad + AdamW grokking run")
    parser.add_argument("--weight_decay", type=float, default=Config.weight_decay)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--max_steps", type=int, default=Config.max_steps)
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()
    cfg = Config(weight_decay=args.weight_decay, seed=args.seed, max_steps=args.max_steps)
    train(cfg, out_dir=args.out_dir)
