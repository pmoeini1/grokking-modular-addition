import argparse
import os
from multiprocessing import Pool, Queue

import psutil

from train import Config, run_name, train

WEIGHT_DECAYS = [0, 0.01, 0.03, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
N_SEEDS = 10
P_CORES = [[0, 1], [2, 3]]  # logical CPUs of the device's 2 performance cores 


def pin_worker(core_queue):
    # runs once when each worker process starts: take one P-core and stay on it
    psutil.Process().cpu_affinity(core_queue.get())


def run_one(job):
    cfg, out_dir = job
    result = train(cfg, out_dir=out_dir, verbose=False)
    cpus = psutil.Process().cpu_affinity()
    return result["name"], result["status"], result["delay"], result["seconds"], cpus


def main():
    parser = argparse.ArgumentParser(description="Run the weight-decay sweep in parallel")
    parser.add_argument("--weight_decays", type=float, nargs="+", default=WEIGHT_DECAYS)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--max_steps", type=int, default=Config.max_steps)
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    # largest weight decay first: those runs fail slowly (they go to the step cap),
    # so starting them early keeps both workers busy until the end
    configs = [Config(weight_decay=wd, seed=s, max_steps=args.max_steps)
               for wd in sorted(args.weight_decays, reverse=True) for s in range(args.seeds)]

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
        for i, (name, status, delay, seconds, cpus) in enumerate(pool.imap_unordered(run_one, jobs), 1):
            print(f"[{i}/{len(todo)}] {name:16s} {status:15s} delay {str(delay):>5s}  "
                  f"{seconds:6.1f} s  cpus {cpus}", flush=True)


if __name__ == "__main__":
    main()
