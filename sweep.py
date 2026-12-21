import argparse
import math
import os
from multiprocessing import Pool, Queue

import psutil

from train import Config, run_name, train

WEIGHT_DECAYS = [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
N_SEEDS = 10
CONTROL_SEEDS = 3          # lambda = 0 runs: no decay, so no collapse expected
CONTROL_STEPS = 60_000
P_CORES = [[0, 1], [2, 3]]  # logical CPUs of the device's 2 performance cores


def step_cap(weight_decay):
    # first sweep: collapse at ~600/lambda steps. allow 2x that, so a later-than-
    # predicted collapse is still caught; never fewer than 3000 steps.
    if weight_decay == 0:
        return CONTROL_STEPS
    return max(3_000, math.ceil(1_200 / weight_decay / 1_000) * 1_000)


def pin_worker(core_queue):
    # runs once when each worker process starts: take one P-core and stay on it
    psutil.Process().cpu_affinity(core_queue.get())


def run_one(job):
    cfg, out_dir = job
    r = train(cfg, out_dir=out_dir, verbose=False)
    return r["name"], r["status"], r["collapse_step"], r["collapse_norm"], r["seconds"]


def main():
    parser = argparse.ArgumentParser(description="Run the weight-decay sweep in parallel")
    parser.add_argument("--weight_decays", type=float, nargs="+", default=WEIGHT_DECAYS)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--control_seeds", type=int, default=CONTROL_SEEDS)
    parser.add_argument("--max_steps", type=int, default=None, help="override every step cap")
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    runs = [(wd, s) for wd in args.weight_decays for s in range(args.seeds)]
    runs += [(0.0, s) for s in range(args.control_seeds)]
    configs = [Config(weight_decay=wd, seed=s, max_steps=args.max_steps or step_cap(wd))
               for wd, s in runs]
    # longest runs first (smallest lambda), so both workers stay busy until the end
    configs.sort(key=lambda c: c.max_steps, reverse=True)

    # skip runs that already have a result file, so a stopped sweep can resume
    todo = [c for c in configs
            if not os.path.exists(os.path.join(args.out_dir, run_name(c) + ".json"))]
    print(f"{len(configs)} runs, {len(configs) - len(todo)} already done, {len(todo)} to go")
    if not todo:
        return

    core_queue = Queue()
    for cores in P_CORES:
        core_queue.put(cores)

    with Pool(len(P_CORES), initializer=pin_worker, initargs=(core_queue,)) as pool:
        jobs = [(c, args.out_dir) for c in todo]
        for i, (name, status, c_step, c_norm, seconds) in enumerate(pool.imap_unordered(run_one, jobs), 1):
            norm = f"{c_norm:5.2f}" if c_norm is not None else "    -"
            print(f"[{i}/{len(todo)}] {name:16s} {status:13s} collapse step {str(c_step):>6s}  "
                  f"norm {norm}  {seconds:7.1f} s", flush=True)


if __name__ == "__main__":
    main()
