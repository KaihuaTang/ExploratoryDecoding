"""
rescore_metric_k.py -- read MPCS / Dist_k / Util_k off the first k outputs of an existing run.

Both diversity metrics are *prefix-computable*. A task file stores its samples in decoding
order (`sample_index` 1..N, and `util_eval.task_similarity` builds the cosine Gram matrix in
that same order), so restricting a run to its first k outputs is exactly

    sim[:k, :k]   and   samples[:k]

and feeding those to the unmodified `util_eval` metric implementations. Nothing is
regenerated and nothing is re-judged: this reads the cached per-task Gram matrices in
<run>/_eval_cache/ that the run's own evaluation pass wrote.

WHEN THE PREFIX *IS* A k-OUTPUT RUN. For methods whose k outputs are drawn i.i.d. --
Direct, min-p, p-less and CFD, where each sample is an independent (task, sample_idx)
generation with no shared state -- the first k outputs of an N-output run are distributed
exactly like a k-output run, so the prefix reading and a fresh k-output run are the same
experiment. That is not true of MoC, ExpEnhance or ExpDecode, where k is a method
parameter (how many concepts are requested / farthest-point-selected / explored), and
those must be run separately at each k.

Independently of that, reading one long run at several k is also the natural way to
separate the *generator's* budget from the *reader's* patience: the k=100 pool read at
k=5 is "the user gave up after five outputs of a hundred-output pool".

Usage:
    python utils/rescore_metric_k.py <run_dir> [<run_dir> ...] \
        [--k 5 10 25 50 100] [--json_out out.json] [--quiet]

Example:
    python utils/rescore_metric_k.py _history_ablation/K_metrick_qwen3/persona/direct_k100

Output per (run, k): mpcs, distinct_k, utility_k, final_ratio, n_tasks. A k larger than the
run's per-task sample count is skipped with a warning.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils import util_eval  # noqa: E402

DEFAULT_KS = (5, 10, 25, 50, 100)


def prefix_metrics(run_dir, k, threshold=util_eval.DEFAULT_CLUSTER_THRESHOLD,
                   patience=util_eval.DEFAULT_USER_PATIENCE,
                   info_metric=util_eval.DEFAULT_INFO_METRIC,
                   quality_mode=util_eval.DEFAULT_QUALITY_MODE):
    """MPCS / Dist_k / Util_k over the first `k` outputs of every task in `run_dir`.

    Uses the same code paths as util_eval.evaluate_all -- cluster_by_similarity for the
    style count, task_utility for the patience-weighted novelty -- so at k equal to the
    run's own sample count this reproduces the run's evaluation.json.
    """
    task_files = util_eval.list_task_files(run_dir)
    if not task_files:
        raise FileNotFoundError(f"no task_*.json in {run_dir}")

    mats, n_clusters, utilities, final_pcts, skipped = [], [], [], [], 0
    for tp in task_files:
        task = util_eval.load_task(tp)
        samples = task.get("samples", [])
        if len(samples) < k:
            skipped += 1
            continue
        # The Gram matrix is cached alongside the task file and is built from
        # task["samples"] in order, so the top-left k x k block is the prefix's Gram.
        sim = util_eval.task_similarity(tp)[0][:k, :k]
        sub = samples[:k]

        mats.append(sim)
        valuable = util_eval.final_1_indices(sub)
        n_clusters.append(len(util_eval.cluster_by_similarity(
            sim[np.ix_(valuable, valuable)], threshold)))
        utilities.append(util_eval.task_utility(sim, sub, patience, info_metric, quality_mode))
        final_pcts.append(util_eval.score_1_pct(sub, "final_score"))

    if not mats:
        raise ValueError(f"{run_dir}: no task has {k} samples")
    avg = np.mean(np.stack(mats, axis=0), axis=0)
    return {
        "k": k,
        "n_tasks": len(mats),
        "n_tasks_skipped": skipped,
        "mpcs": round(util_eval.upper_tri_mean(avg), 4),
        f"distinct_{k}": round(float(np.mean(n_clusters)), 2),
        f"utility_{k}": round(float(np.mean(utilities)), 4),
        "final_ratio": round(float(np.mean(final_pcts)), 1),
    }


def main():
    ap = argparse.ArgumentParser(
        description="MPCS / Dist_k / Util_k over the first k outputs of existing run(s).")
    ap.add_argument("run_dirs", nargs="+", help="run directories holding task_*.json")
    ap.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_KS),
                    help=f"output budgets to read (default: {' '.join(map(str, DEFAULT_KS))})")
    ap.add_argument("--threshold", type=float, default=util_eval.DEFAULT_CLUSTER_THRESHOLD)
    ap.add_argument("--patience", type=float, default=util_eval.DEFAULT_USER_PATIENCE)
    ap.add_argument("--info-metric", choices=util_eval.INFO_METRICS,
                    default=util_eval.DEFAULT_INFO_METRIC)
    ap.add_argument("--quality-mode", choices=util_eval.QUALITY_MODES,
                    default=util_eval.DEFAULT_QUALITY_MODE)
    ap.add_argument("--json_out", default=None, help="also write the results as JSON here")
    ap.add_argument("--quiet", action="store_true", help="only print the table rows")
    cli = ap.parse_args()

    out = {}
    for run_dir in cli.run_dirs:
        n_avail = util_eval.per_task_sample_count(run_dir)
        if not cli.quiet:
            print(f"\n=== {run_dir}   ({n_avail} samples/task)")
            print(f"{'k':>5} {'MPCS':>8} {'Dist_k':>8} {'Util_k':>8} {'final%':>7} {'tasks':>6}")
        rows = []
        for k in sorted(cli.k):
            if k > n_avail:
                if not cli.quiet:
                    print(f"{k:>5}   -- run has only {n_avail} samples/task, skipped")
                continue
            m = prefix_metrics(run_dir, k, cli.threshold, cli.patience,
                               cli.info_metric, cli.quality_mode)
            rows.append(m)
            print(f"{k:>5} {m['mpcs']:>8.4f} {m[f'distinct_{k}']:>8.2f} "
                  f"{m[f'utility_{k}']:>8.4f} {m['final_ratio']:>7.1f} {m['n_tasks']:>6}")
        out[os.path.abspath(run_dir)] = rows

    if cli.json_out:
        with open(cli.json_out, "w") as f:
            json.dump(out, f, indent=1)
        print(f"\nwrote {cli.json_out}")


if __name__ == "__main__":
    main()
