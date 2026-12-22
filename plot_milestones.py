import argparse
import glob
import json
import os
import statistics

import matplotlib.pyplot as plt

FIT, GROK, COLLAPSE = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def first_step(history, condition):
    return next((row["step"] for row in history if condition(row)), None)


def collapse_step(history):
    # last time test acc falls through 50% and never comes back above it.
    # None if the run was still at or above 50% at its last step (not collapsed yet).
    if history[-1]["test_acc"] >= 0.5:
        return None
    prev, drop = 0.0, None
    for row in history:
        if prev >= 0.5 > row["test_acc"]:
            drop = row["step"]
        prev = row["test_acc"]
    return drop


def load_runs(results_dir, loss_threshold):
    runs = []
    for path in glob.glob(os.path.join(results_dir, "*.json")):
        with open(path) as f:
            r = json.load(f)
        h = r["history"]
        runs.append(dict(
            wd=r["config"]["weight_decay"],
            seed=r["config"]["seed"],
            fit=first_step(h, lambda row: row["train_loss"] < loss_threshold),
            grok=r["step_test"],
            collapse=collapse_step(h),
            last_step=h[-1]["step"],
        ))
    return runs


def median_or_none(values, n_runs):
    # median over all runs, where a missing value counts as "later than anything".
    # only defined if more than half the runs have a value.
    if len(values) * 2 <= n_runs:
        return None
    padded = sorted(values) + [float("inf")] * (n_runs - len(values))
    m = statistics.median(padded)
    return m if m != float("inf") else None


def main():
    parser = argparse.ArgumentParser(description="Weight decay vs steps to fit, grok and collapse")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--loss_threshold", type=float, default=0.1,
                        help="'low train loss' = train loss below this")
    parser.add_argument("--out", default=os.path.join("plots", "milestones.png"))
    args = parser.parse_args()

    runs = load_runs(args.results_dir, args.loss_threshold)
    decays = sorted({r["wd"] for r in runs if r["wd"] > 0})
    seeds = sorted({r["seed"] for r in runs})

    def jitter(wd, seed):
        # spread the seeds a little sideways so overlapping dots stay visible
        mid = (len(seeds) - 1) / 2
        return wd * (1 + 0.06 * (seed - mid) / max(mid, 1))

    fig, ax = plt.subplots(figsize=(9, 5.8), dpi=150)
    series = [("fit", f"Train loss < {args.loss_threshold:g}", FIT),
              ("grok", "Test accuracy ≥ 99% (grokked)", GROK),
              ("collapse", "Test accuracy falls below 50% (collapse)", COLLAPSE)]

    print(f"{'lambda':>7s} " + " ".join(f"{key:>18s}" for key, _, _ in series))
    medians = {key: [] for key, _, _ in series}
    for wd in decays:
        group = [r for r in runs if r["wd"] == wd]
        cells = []
        for key, _, color in series:
            hit = [r for r in group if r[key] is not None]
            ax.scatter([jitter(wd, r["seed"]) for r in hit], [r[key] for r in hit],
                       s=22, color=color, alpha=0.55, linewidths=0, zorder=3)
            if key == "collapse":
                # runs that hadn't collapsed by their step cap: hollow triangle at the cap
                missed = [r for r in group if r[key] is None]
                ax.scatter([jitter(wd, r["seed"]) for r in missed], [r["last_step"] for r in missed],
                           s=34, marker="^", facecolors="none", edgecolors=color,
                           linewidths=1.2, zorder=3)
            m = median_or_none([r[key] for r in hit], len(group))
            medians[key].append((wd, m))
            cells.append(f"{len(hit):2d}/{len(group)} med {m:>8.0f}" if m else f"{len(hit):2d}/{len(group)} med      n/a")
        print(f"{wd:7g} " + " ".join(f"{c:>18s}" for c in cells))

    # median lines. fit and grok meet at large lambda, so they are named at their
    # left end (where they sit apart); collapse is named at its right end.
    short = {"fit": "Low train loss", "grok": "Grokked", "collapse": "Collapse"}
    for key, label, color in series:
        pts = [(wd, m) for wd, m in medians[key] if m is not None]
        ax.plot(*zip(*pts), color=color, linewidth=2, zorder=4, label=label)
        at_right = key == "collapse"
        wd_lab, m_lab = pts[-1] if at_right else pts[0]
        ax.annotate(short[key], (wd_lab, m_lab), xytext=(10 if at_right else -14, 0),
                    textcoords="offset points", va="center", ha="left" if at_right else "right",
                    fontsize=9, color=TEXT)

    # reference: the collapse prediction from the first sweep
    xs = [decays[0] * 0.8, decays[-1] * 1.25]
    ax.plot(xs, [630 / x for x in xs], color=TEXT_2, linewidth=1, linestyle="--", zorder=2)
    ax.annotate("630 / λ", (xs[-1], 630 / xs[-1]), xytext=(4, -10), textcoords="offset points",
                fontsize=9, color=TEXT_2)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(decays)
    ax.set_xticklabels([f"{wd:g}" for wd in decays])
    ax.minorticks_off()
    ax.set_xlim(decays[0] * 0.35, decays[-1] * 1.9)  # room for the left-end labels
    ax.set_xlabel("Weight decay λ (log scale)", color=TEXT_2)
    ax.set_ylabel("Training step (log scale)", color=TEXT_2)
    ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)

    # lambda = 0 can't sit on a log axis: summarize it in the subtitle instead
    zero = [r for r in runs if r["wd"] == 0]
    note = ""
    if zero:
        collapsed = sum(r["collapse"] is not None for r in zero)
        note = (f"   λ = 0 ({len(zero)} seeds, not plotted): grokked at steps "
                f"{min(r['grok'] for r in zero if r['grok'])}–{max(r['grok'] for r in zero if r['grok'])}, "
                f"{collapsed} collapsed within {max(r['last_step'] for r in zero):,} steps.")
    fig.suptitle("OrthoGrad + AdamW on (a + b) mod 53: when each milestone happens",
                 x=0.07, ha="left", fontsize=12, color=TEXT)
    ax.set_title(f"Dots = single runs, lines = median over seeds, ▲ = not collapsed by the step cap.{note}",
                 loc="left", fontsize=8, color=TEXT_2, wrap=True)
    ax.legend(loc="upper right", fontsize=8, frameon=False, labelcolor=TEXT)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
