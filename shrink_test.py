import argparse
import glob
import json
import os
import statistics

import matplotlib.pyplot as plt
import psutil
import torch

from data import get_data
from model import Transformer
from train import Config, run_name, train

# Experiment 1: shrink trained models by hand, with no training, and see at what
# weight norm accuracy breaks. Multiplying every weight by c is what decoupled weight
# decay does each step, so this is "weight decay without the gradient".
#
# two kinds of starting model:
#   lambda0:   trained 2000 steps with no decay. grokked, norm ~27, never shrunk.
#   lambda0.1: trained 3000 steps at lambda = 0.1. grokked, already shrunk by
#              training to norm ~20, but before its collapse (~6500 steps).
SOURCES = {"lambda0": (0.0, 2_000), "lambda0.1": (0.1, 3_000)}
UNIFORM_SCALES = [round(1 - 0.01 * i, 2) for i in range(81)]    
TENSOR_SCALES = [round(1 - 0.05 * i, 2) for i in range(21)]      
TRAINING_COLLAPSE_NORM = 15.6  # median norm at the 50% drop in the sweep

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID, CONTEXT = "#191919", "#666666", "#e6e6e6", "#b5b5b5"


def get_model(source, seed, out_dir):
    # train the starting model once and save it; later runs load the saved weights
    wd, steps = SOURCES[source]
    cfg = Config(weight_decay=wd, seed=seed, max_steps=steps)
    folder = os.path.join(out_dir, source)
    path = os.path.join(folder, run_name(cfg) + ".pt")
    if not os.path.exists(path):
        train(cfg, out_dir=folder, verbose=False, save_model=True)
    model = Transformer(cfg.d_model, cfg.n_heads, cfg.d_mlp)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model, cfg


@torch.no_grad()
def evaluate(model, data):
    (x_tr, y_tr), (x_te, y_te) = data
    train_acc = (model(x_tr).argmax(-1) == y_tr).float().mean().item()
    test_acc = (model(x_te).argmax(-1) == y_te).float().mean().item()
    norm = sum((p ** 2).sum().item() for p in model.parameters()) ** 0.5
    return dict(norm=norm, train_acc=train_acc, test_acc=test_acc)


@torch.no_grad()
def scaled(model, original, c, only=None):
    # set the weights to c * original: every tensor, or only the one named `only`
    for name, p in model.named_parameters():
        p.copy_(original[name] * (c if only in (None, name) else 1.0))
    return model


def first_below(curve, key, level):
    # walking from c = 1 downward, the first point where accuracy is below `level`
    return next((pt for pt in curve if pt[key] < level), None)


def run(seeds, out_dir):
    summary = {}
    for source in SOURCES:
        summary[source] = []
        for seed in seeds:
            model, cfg = get_model(source, seed, out_dir)
            data = get_data(cfg.train_frac, cfg.seed)
            original = {n: p.detach().clone() for n, p in model.named_parameters()}

            # (a) shrink every tensor together
            uniform = [dict(c=c, **evaluate(scaled(model, original, c), data))
                       for c in UNIFORM_SCALES]
            # (b) shrink one tensor at a time, others untouched
            per_tensor = {}
            for name in original:
                curve = [dict(c=c, **evaluate(scaled(model, original, c, only=name), data))
                         for c in TENSOR_SCALES]
                drop = first_below(curve, "test_acc", 0.5)
                per_tensor[name] = dict(curve=curve, c50=drop["c"] if drop else None)

            p90 = first_below(uniform, "test_acc", 0.9)
            p50 = first_below(uniform, "test_acc", 0.5)
            row = dict(seed=seed, start=uniform[0], uniform=uniform, per_tensor=per_tensor,
                       norm90=p90["norm"] if p90 else None, norm50=p50["norm"] if p50 else None)
            summary[source].append(row)
            print(f"{source:9s} seed {seed}: start norm {uniform[0]['norm']:5.2f}, "
                  f"test {uniform[0]['test_acc']:.3f} | test < 90% at norm "
                  f"{row['norm90'] or float('nan'):5.2f}, < 50% at norm {row['norm50'] or float('nan'):5.2f}")
    return summary


def training_path(results_dir):
    # (norm, test acc) along real training runs with decay, after they first grokked
    pts = []
    for path in glob.glob(os.path.join(results_dir, "*.json")):
        with open(path) as f:
            r = json.load(f)
        if r["config"]["weight_decay"] >= 0.03 and r["step_test"] is not None:
            pts += [(row["weight_norm"], row["test_acc"]) for row in r["history"]
                    if row["step"] >= r["step_test"]]
    return pts


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def plot_uniform(summary, results_dir, path):
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
    pts = training_path(results_dir)
    if pts:
        ax.scatter(*zip(*pts), s=4, color=CONTEXT, alpha=0.35, linewidths=0, zorder=2,
                   label="During training with decay (λ ≥ 0.03, after grokking)")
    for source, color, label in [("lambda0", BLUE, "Shrunk by hand: model trained with λ = 0"),
                                 ("lambda0.1", ORANGE, "Shrunk by hand: model trained with λ = 0.1")]:
        for i, row in enumerate(summary[source]):
            ax.plot([p["norm"] for p in row["uniform"]], [p["test_acc"] for p in row["uniform"]],
                    color=color, linewidth=1.5, alpha=0.85, zorder=3, label=label if i == 0 else None)
    ax.axvline(TRAINING_COLLAPSE_NORM, color=TEXT_2, linewidth=1, linestyle="--", zorder=2)
    ax.annotate(f"median collapse norm\nin training ({TRAINING_COLLAPSE_NORM})",
                (TRAINING_COLLAPSE_NORM, 0.6), xytext=(6, 0), textcoords="offset points",
                fontsize=8, color=TEXT_2)
    ax.set_xlabel("Total weight norm", color=TEXT_2)
    ax.set_ylabel("Test accuracy", color=TEXT_2)
    style(ax)
    fig.suptitle("Shrinking trained models by hand vs. shrinking them by training",
                 x=0.07, ha="left", fontsize=12, color=TEXT)
    ax.set_title("Each colored line is one seed: every weight multiplied by c = 1.00 … 0.20, no training. "
                 "Gray: real training runs.", loc="left", fontsize=8, color=TEXT_2)
    ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=TEXT, markerscale=3)
    fig.tight_layout()
    fig.savefig(path)


def plot_per_tensor(summary, path):
    names = list(summary["lambda0"][0]["per_tensor"])
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    for j, (source, color, label) in enumerate([("lambda0", BLUE, "Model trained with λ = 0"),
                                                ("lambda0.1", ORANGE, "Model trained with λ = 0.1")]):
        offset = -0.15 if j == 0 else 0.15
        for i, name in enumerate(names):
            c50s = [row["per_tensor"][name]["c50"] for row in summary[source]]
            hit = [c for c in c50s if c is not None]
            ax.scatter(hit, [i + offset] * len(hit), s=30, color=color, alpha=0.8, linewidths=0,
                       zorder=3, label=label if i == 0 else None)
            n_never = len(c50s) - len(hit)
            if n_never:  # still >= 50% even with this tensor set to zero
                ax.scatter([-0.04], [i + offset], s=34, marker="<", facecolors="none",
                           edgecolors=color, linewidths=1.2, zorder=3)
                ax.annotate(f"{n_never}× never", (-0.04, i + offset), xytext=(-8, 0),
                            textcoords="offset points", ha="right", va="center", fontsize=7, color=TEXT_2)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(-0.3, 1.02)
    ax.set_xlabel("Scale factor c at which test accuracy falls below 50% (only this tensor scaled)",
                  color=TEXT_2)
    style(ax)
    fig.suptitle("Which weight tensor can least afford to shrink?", x=0.07, ha="left",
                 fontsize=12, color=TEXT)
    ax.set_title("Each dot is one seed. Further right = breaks after less shrinking = more fragile. "
                 "◁ = still ≥ 50% at c = 0.", loc="left", fontsize=8, color=TEXT_2)
    ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description="Experiment 1: shrink trained models by hand")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out_dir", default="shrink")
    parser.add_argument("--results_dir", default="results", help="sweep results, for the gray training path")
    args = parser.parse_args()

    psutil.Process().cpu_affinity([0, 1, 2, 3])  # performance cores only
    torch.set_num_threads(1)
    summary = run(range(args.seeds), args.out_dir)

    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f)
    os.makedirs("plots", exist_ok=True)
    plot_uniform(summary, args.results_dir, os.path.join("plots", "shrink_uniform.png"))
    plot_per_tensor(summary, os.path.join("plots", "shrink_per_tensor.png"))

    for source in SOURCES:
        n50 = [r["norm50"] for r in summary[source] if r["norm50"]]
        n90 = [r["norm90"] for r in summary[source] if r["norm90"]]
        print(f"{source}: median norm at test < 90%: {statistics.median(n90):.2f}, "
              f"< 50%: {statistics.median(n50):.2f}   (training: ~17.5 and {TRAINING_COLLAPSE_NORM})")
    print("saved plots/shrink_uniform.png, plots/shrink_per_tensor.png")


if __name__ == "__main__":
    main()
