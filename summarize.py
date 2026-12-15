import os
import sys
import glob
import json
import numpy as np


def summarize(exp_dir):
    """Mean and sample standard deviation over the seeds of an experiment directory (errors in %)."""
    files = sorted(glob.glob(os.path.join(exp_dir, "seed=*", "metrics.json")))
    runs = []
    for file in files:
        with open(file, "r") as f:
            runs.append(json.load(f))
    if len(runs) == 0:
        print(f"No metrics found in {exp_dir}")
        return

    num_recur = min(len(run["error"]) for run in runs)
    if num_recur < max(len(run["error"]) for run in runs):
        print(f"Warning ! Not all seeds are finished, using their first {num_recur} recurrence(s)")
    print(f"{exp_dir}: {len(runs)} seed(s), {num_recur} recurrence(s)")
    for name, key in [("error", "error"), ("re-entry error", "reentry_error"), ("visit-average error", "visit_error")]:
        values = 100 * np.array([run[key][:num_recur] for run in runs])
        first, final = values[:, 0], values[:, -1]
        print(f"  {name:<20s} first: {first.mean():6.2f} +- {first.std(ddof=min(1, len(runs) - 1)):4.2f}"
              f"   final: {final.mean():6.2f} +- {final.std(ddof=min(1, len(runs) - 1)):4.2f}"
              f"   delta: {(final - first).mean():+6.2f}   mean: {values.mean():6.2f}")
    if all(len(run["rank"]) > 0 for run in runs):
        rank = np.array([run["rank"][num_recur - 1] for run in runs])
        print(f"  {'memory rank':<20s} final: {rank.mean():6.1f} +- {rank.std(ddof=min(1, len(runs) - 1)):4.1f}")
    if all("heldout_error" in run for run in runs):
        heldout = 100 * np.array([run["heldout_error"]["avg"] for run in runs])
        print(f"  {'held-out error':<20s} mean: {heldout.mean():6.2f} +- {heldout.std(ddof=min(1, len(runs) - 1)):4.2f}")


if __name__ == '__main__':
    # e.g. python summarize.py output/cifar100_c/Hendrycks2020AugMix_ResNeXt/eata_engram/continual_delta=0.0_bs=200
    for exp_dir in sys.argv[1:]:
        summarize(exp_dir)
