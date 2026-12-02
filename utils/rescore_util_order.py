"""Re-score utility_k under a uniform seeded reading order.

Util_k (vendi + hard-cut) is order-dependent: a method that emits its outputs in
a systematic order (e.g. greedy farthest-point selection, which emits the most
extreme candidates first) is scored differently than under a neutral order. This
script recomputes Util_k for a run directory under a seeded *uniform random*
reading order (averaged over several permutation seeds), reusing the exact
task_utility implementation of util_eval.py and the disk-cached cosine Gram
matrices. It first prints the native-order value as a self-check; that value must
equal the utility in the run's evaluation.json.

Usage:
    python utils/rescore_util_order.py <run_dir> [n_seeds]

The cosine Gram matrices are read from <run_dir>/_eval_cache (populated by a
prior util_eval.evaluate_all run). A warm cache is required for a CPU-only
reproduction; on a cold cache util_eval recomputes embeddings on EMBED_DEVICE
(default cuda:7).
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import util_eval as U


def rescore(run_dir: str, n_seeds: int = 5):
    native, permuted = [], []
    for tp in U.list_task_files(run_dir):
        task = U.load_task(tp)
        samples = task.get("samples", [])
        if not samples:
            continue
        sim = U.task_similarity(tp)[0]
        native.append(U.task_utility(sim, samples, U.DEFAULT_USER_PATIENCE,
                                     U.DEFAULT_INFO_METRIC, U.DEFAULT_QUALITY_MODE))
        vals = []
        for seed in range(n_seeds):
            p = np.random.default_rng(seed).permutation(len(samples))
            vals.append(U.task_utility(sim[np.ix_(p, p)], [samples[i] for i in p],
                                       U.DEFAULT_USER_PATIENCE, U.DEFAULT_INFO_METRIC,
                                       U.DEFAULT_QUALITY_MODE))
        permuted.append(float(np.mean(vals)))
    return round(float(np.mean(native)), 4), round(float(np.mean(permuted)), 4)


if __name__ == "__main__":
    run_dir = sys.argv[1]
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    nat, uni = rescore(run_dir, n_seeds)
    print(f"native-order Util (== evaluation.json): {nat:.4f}")
    print(f"uniform-order Util (mean of {n_seeds} seeds): {uni:.4f}")
