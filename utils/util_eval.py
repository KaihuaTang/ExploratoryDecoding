"""
Shared evaluation metrics over an experiment output folder.

An "output folder" is a directory holding the per-task result JSONs
(`task_*.json`), e.g. `_history/<experiment>`. Each dashboard metric is an
independent function `metric(output_dir) -> value`:

- avg_matrix_mean_similarity  "Avg-Matrix Mean Similarity": upper-triangle
                              mean of the element-wise average of all
                              per-task cosine-similarity matrices.
- avg_distinct_k              "distinct_<k>": mean per-task count of distinct
                              style clusters over the final-1 samples
                              (complete-linkage at `threshold`); k is the
                              per-task sample count (per_task_sample_count).
- avg_utility_k               "utility_<k>": mean per-task patience-weighted
                              new-information utility over the k decoded samples
                              read in decoding order. A user reads samples one by
                              one, continuing only with probability `patience`;
                              each sample is worth its novelty discounted by
                              patience**(i-1). Novelty is scored by `info_metric`
                              ("vendi" = marginal Vendi / effective new distinct
                              styles, the default; "dpp" = determinantal-volume
                              residual) and gated by validity per `quality_mode`.
- final_ratio                 "final_ratio"
- valid_ratio                 "valid_ratio"
- compliance_ratio            "compliance_ratio"
                              Macro averages (each task weighted equally) of
                              the per-task percentage of samples whose score
                              is exactly 1 — any other value (0, legacy 2,
                              -1, missing) does not qualify.
- evaluate_all                all of the above in one dict.

The machinery the metrics need — the Qwen3-Embedding-4B engine, the per-task
cosine-similarity matrices with their disk cache, the style clustering — also
lives here, so `analysis/report.py` and any batch script share a single
implementation.

CLI:
    python utils/util_eval.py <run-directory>
"""

import hashlib
import json
import sys
import threading
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# For the lazy `from models.qwen3_embed_engine import ...` in get_engine when
# this file runs as a CLI (sys.path[0] is utils/, not the project root).
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Similarity matrices are GPU-expensive, so they are disk-cached right inside
# the output folder they belong to: <output_dir>/_eval_cache/task_XXX.npz.
# The content fingerprint stored with each matrix guards against stale data,
# so a changed task json is recomputed automatically.
EVAL_CACHE_DIRNAME = "_eval_cache"

from models.paper_config import EMBEDDING_MODEL as EMBED_MODEL_PATH, EMBED_DEVICE

DEFAULT_CLUSTER_THRESHOLD = 0.75

# Utility metric: after viewing a sample the user continues to the next with
# this probability, so the i-th sample (1-based) is reached with probability
# patience**(i-1). Lower = more impatient. Tunable per call / via --patience.
DEFAULT_USER_PATIENCE = 0.9

# How utility_<k> scores each sample's *new information* vs. the samples already
# seen (see the Utility section for the derivation; the empirical comparison of
# the candidate axes is in persona_test_logs.txt's UTILITY_K COMPUTATION SWEEP):
#   - "vendi"   (DEFAULT): marginal Vendi-score contribution — the increase in
#               the "effective number of distinct styles" (exp of the von-Neumann
#               entropy of the cosine Gram matrix) from adding this sample. A
#               threshold-free, whole-set generalisation of distinct_<k>: a sample
#               that lies in the span of the styles already seen adds ~0, an
#               orthogonal new style adds ~1. Tracks genuine distinctness far
#               better than the nearest-neighbour axes (per-task Spearman vs.
#               distinct_<k>: 0.81 vs. 0.55 for maxcos) and never inverts the
#               method ranking. Robust to lexical noise by construction (a
#               reworded duplicate is embedding-stale -> ~0 marginal), so it needs
#               no lexical guard.
#   - "dpp"     determinantal-volume residual: the conditional variance of this
#               sample's unit embedding given the earlier ones (squared sine to
#               their span = Cholesky pivot of the ridge-regularised Gram). The
#               linear/log-det cousin of "vendi"; also whole-set, also ~0.78. A
#               numerically-equivalent (per-task Spearman ~0.99 with vendi)
#               robustness check — kept, but vendi is the better-justified default
#               (it telescopes to an interpretable effective-distinct count and
#               carries no ridge hyper-parameter).
#
# The legacy nearest-neighbour ("maxcos"), lexical self-BLEU ("selfbleu") and 2x2
# ("joint") axes were removed on 2026-06-22: maxcos is blind to set-level
# redundancy and squeezed by anisotropy, selfbleu anti-correlates with semantic
# distinctness (it rewards 换词不换意 reworded noise), and joint added nothing
# vendi/dpp don't. Their numbers live in persona_test_logs.txt's history.
DEFAULT_INFO_METRIC = "vendi"
INFO_METRICS = ("vendi", "dpp")

# How the per-sample novelties are aggregated into a per-task utility:
#   - "valuable" : novelty is computed over ONLY the valuable (final-1)
#               samples — exactly the subset distinct_<k> clusters — each
#               discounted by patience**(its original decode position). No hard
#               stop: invalid samples neither contribute nor abort the read; they
#               just push the valuable samples to later (more-discounted)
#               positions. This keeps utility a quality-aware, order-sensitive
#               quantity while removing the compliance cliff that decoupled it
#               from diversity.
#   - "hardcut" : novelty over ALL samples in decode order, zeroed from
#               the first non-final-1 sample on (the user abandons the list at the
#               first bad sample). The historical aggregation; the hard cutoff was
#               the dominant reason utility_<k> decoupled from distinct_<k>.
DEFAULT_QUALITY_MODE = "hardcut"
QUALITY_MODES = ("valuable", "hardcut")
# Ridge added to the cosine Gram's diagonal for the "dpp" residual (keeps the
# linear solve well-conditioned when samples are near-collinear).
DPP_RIDGE = 1e-3

# Dashboard score name -> per-sample key in task_*.json.
SCORE_KEYS = {"final": "final_score", "valid": "valid_score", "compliance": "compliance_score"}


# ==================== Embedding engine (lazy singleton) ====================

_engine = None
_engine_lock = threading.Lock()


def get_engine() -> "Qwen3EmbeddingEngine":
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                # Lazy import: keeps `import util_eval` free of torch/GPU —
                # the model only loads when an uncached similarity matrix
                # actually needs computing (score metrics never do).
                from models.qwen3_embed_engine import Qwen3EmbeddingEngine
                print(f"[util_eval] Loading {EMBED_MODEL_PATH} on {EMBED_DEVICE} ...")
                _engine = Qwen3EmbeddingEngine(EMBED_MODEL_PATH, EMBED_DEVICE)
                print("[util_eval] Embedding engine ready.")
    return _engine


# ==================== Task loading ====================


def list_task_files(output_dir: str | Path) -> list[Path]:
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return []
    return sorted(output_dir.glob("task_*.json"))


def load_task(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def task_contents(task: dict) -> list[str]:
    return [s.get("content", "") for s in task.get("samples", [])]


def per_task_sample_count(output_dir: str | Path) -> int:
    """The number of samples decoded per task (the N of N-sample decoding),
    read from the first task file. 0 when the folder has no tasks. This is the
    `k` of the `distinct_k` metric — the total sampled count, not the count of
    valuable (final-1) samples that actually enter the clustering."""
    task_files = list_task_files(output_dir)
    if not task_files:
        return 0
    return len(load_task(task_files[0]).get("samples", []))


# ==================== Similarity computation + cache ====================


def _fingerprint(contents: list[str]) -> str:
    h = hashlib.sha1()
    h.update(json.dumps([str(EMBED_MODEL_PATH), contents], ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def compute_similarity(contents: list[str]) -> np.ndarray:
    if not contents:
        return np.zeros((0, 0), dtype=np.float32)
    engine = get_engine()
    emb = engine.encode_documents(contents)
    sim = engine.similarity(emb, emb)
    # `sim` is a torch tensor; convert to numpy.
    if hasattr(sim, "cpu"):
        sim = sim.cpu().numpy()
    else:
        sim = np.asarray(sim)
    return sim.astype(np.float32)


def task_similarity(task_path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Per-task cosine-similarity matrix (disk-cached) + sample contents."""
    task_path = Path(task_path)
    task = load_task(task_path)
    contents = task_contents(task)
    fp = _fingerprint(contents)

    cache_subdir = task_path.parent / EVAL_CACHE_DIRNAME
    cache_subdir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_subdir / f"{task_path.stem}.npz"

    if cache_file.exists():
        try:
            with np.load(cache_file, allow_pickle=False) as data:
                if str(data["fingerprint"]) == fp:
                    return data["sim"].astype(np.float32), contents
        except Exception as e:
            print(f"[util_eval] cache read failed for {cache_file}: {e}")

    print(f"[util_eval] Computing similarity for "
          f"{task_path.parent.name}/{task_path.name} ({len(contents)} samples) ...")
    sim = compute_similarity(contents)
    try:
        np.savez_compressed(cache_file, sim=sim, fingerprint=np.array(fp))
    except Exception as e:
        print(f"[util_eval] cache write failed for {cache_file}: {e}")
    return sim, contents


def upper_tri_mean(sim: np.ndarray) -> float:
    n = sim.shape[0]
    if n < 2:
        return 0.0
    iu = np.triu_indices(n, k=1)
    return float(sim[iu].mean())


def average_similarity_matrix(output_dir: str | Path) -> np.ndarray:
    """Element-wise mean of the per-task similarity matrices. Tasks whose
    sample count differs from the first task's are skipped (they cannot be
    stacked)."""
    matrices = []
    expected_n = None
    for tp in list_task_files(output_dir):
        sim, _contents = task_similarity(tp)
        n = sim.shape[0]
        if expected_n is None:
            expected_n = n
        if n == expected_n and n > 0:
            matrices.append(sim)
        else:
            print(f"[util_eval] Skipping {tp.name} for averaging "
                  f"(n={n}, expected={expected_n})")
    if not matrices:
        return np.zeros((0, 0), dtype=np.float32)
    return np.mean(np.stack(matrices, axis=0), axis=0)


# ==================== Style clustering (rule-based) ====================


def cluster_by_similarity(sim: np.ndarray, threshold: float) -> list[list[int]]:
    """Rule-based style clustering over a cosine-similarity matrix.

    Every sample starts as its own cluster (3a); a sample merges into a
    cluster only when its similarity with EVERY member of that cluster is
    >= threshold (3b); merging iterates until no merge is possible (3c).
    Implemented as complete-linkage agglomeration — two clusters merge only
    when ALL cross-pair similarities are >= threshold, which for a singleton
    is exactly rule 3b — taking the most compatible pair (highest minimum
    cross similarity) first, so the result is deterministic and a full fixed
    point: at threshold 0 everything collapses into one cluster, at
    threshold > max(sim) nothing merges.

    Returns clusters as sorted lists of row indices into `sim`, largest
    cluster first (ties broken by smallest member index).
    """
    n = int(sim.shape[0])
    if n == 0:
        return []
    members = [[i] for i in range(n)]
    # link[a, b] = min cross-pair similarity between clusters a and b
    # (complete linkage); -inf marks self-pairs and retired clusters.
    link = sim.astype(np.float64).copy()
    np.fill_diagonal(link, -np.inf)
    while True:
        a, b = np.unravel_index(int(np.argmax(link)), link.shape)
        if link[a, b] < threshold:
            break
        members[a].extend(members[b])
        members[b] = []
        merged_row = np.minimum(link[a], link[b])
        link[a, :] = merged_row
        link[:, a] = merged_row
        link[a, a] = -np.inf
        link[b, :] = -np.inf
        link[:, b] = -np.inf
    clusters = [sorted(c) for c in members if c]
    clusters.sort(key=lambda c: (-len(c), c[0]))
    return clusters


def final_1_indices(samples: list[dict]) -> list[int]:
    """Indices of the valuable samples (final_score exactly 1)."""
    return [i for i, s in enumerate(samples) if s.get("final_score") == 1]


def per_task_style_cluster_sizes(
    output_dir: str | Path,
    threshold: float = DEFAULT_CLUSTER_THRESHOLD,
) -> list[list[int]]:
    """Per task: the style-cluster sizes (largest cluster first) of its
    final-1 samples at `threshold` — the shared backbone of
    `avg_distinct_k` and report.py's /api/cluster_avg distribution."""
    per_task_sizes = []
    for tp in list_task_files(output_dir):
        sim, _contents = task_similarity(tp)
        valuable = final_1_indices(load_task(tp).get("samples", []))
        clusters = cluster_by_similarity(sim[np.ix_(valuable, valuable)], threshold)
        per_task_sizes.append([len(c) for c in clusters])
    return per_task_sizes


# ==================== Utility (patience-weighted novelty) ====================
#
# utility_<k> models the *new information* a user accrues reading a task's
# samples one by one. It is the patience-discounted sum of each sample's novelty
# vs. the samples already seen. Two design axes (see the constants block):
#
#   info_metric  — how one sample's novelty is scored. The default "vendi" is the
#     marginal Vendi-score contribution: Vendi(S) = exp(-Σ λ_i log λ_i) over the
#     eigenvalues λ of the cosine Gram matrix normalised by its trace (Friedman &
#     Dieng 2022) is the "effective number of distinct samples" — a continuous,
#     threshold-free version of distinct_<k>; the marginal of adding sample i is
#     Vendi(1..i) - Vendi(1..i-1). Because it is computed on the embedding Gram it
#     measures *semantic* novelty, so a reworded duplicate is embedding-stale and
#     contributes ~0 with no need for a separate lexical axis. "dpp" is its
#     determinantal-volume cousin (residual variance / Cholesky pivot) — a near-
#     equivalent robustness check.
#
#   quality_mode — "hardcut" stops on the first invalid or off-task response
#     (paper default). The "valuable" ablation skips failed samples and continues.


def dpp_novelties(sim: np.ndarray, ridge: float = DPP_RIDGE) -> list[float]:
    """Per-sample determinantal-volume novelty in decoding order: the conditional
    variance of sample i's unit embedding given the earlier ones — i.e. the
    squared sine of the angle between i and the *span* of the earlier embeddings,
    = 1 - s_i^T (S_<i + ridge·I)^-1 s_i, where S is the cosine Gram matrix. This
    is the Cholesky pivot / DPP marginal log-volume gain (in linear form),
    clipped to [0, 1]. Unlike `emb_novelties` it discounts a sample that is a
    linear blend of several earlier styles, not only one near-duplicate. The
    first sample is all-novel (1.0)."""
    n = int(sim.shape[0])
    out = [1.0] * n
    A = sim.astype(np.float64) + ridge * np.eye(n)
    for i in range(1, n):
        s = A[i, :i]
        try:
            resid = A[i, i] - float(s @ np.linalg.solve(A[:i, :i], s))
        except np.linalg.LinAlgError:
            resid = 1.0
        out[i] = float(np.clip(resid, 0.0, 1.0))
    return out


def _vendi_score(sim: np.ndarray) -> float:
    """Vendi score of a cosine Gram matrix: exp(-Σ λ log λ) over the eigenvalues
    of sim/trace(sim) — the "effective number of distinct samples" (Friedman &
    Dieng 2022). 0 samples -> 0.0; identical samples -> 1.0; n orthogonal
    samples -> n."""
    n = int(sim.shape[0])
    if n == 0:
        return 0.0
    w = np.linalg.eigvalsh(sim.astype(np.float64) / n)
    w = w[w > 1e-12]
    return float(np.exp(-(w * np.log(w)).sum()))


def vendi_novelties(sim: np.ndarray) -> list[float]:
    """Per-sample Vendi novelty in decoding order: the marginal increase in the
    effective number of distinct styles from adding sample i, i.e.
    Vendi(0..i) - Vendi(0..i-1) on the cosine Gram matrix, clipped at 0. The
    increments telescope to Vendi(all) — the whole-set effective-distinct count —
    so summing them is a soft, threshold-free distinct_<k>. The first sample
    contributes Vendi of a singleton = 1.0."""
    n = int(sim.shape[0])
    out = [1.0] * n
    prev = 1.0
    for i in range(1, n):
        cur = _vendi_score(sim[:i + 1, :i + 1])
        out[i] = max(cur - prev, 0.0)
        prev = cur
    return out


def sample_infos(sim, info_metric: str = DEFAULT_INFO_METRIC) -> list[float]:
    """Per-sample new-information score (aligned with the samples) under
    `info_metric`, computed from the cosine Gram matrix `sim`:
    - "vendi": marginal Vendi contribution — effective new distinct styles,
    - "dpp":   determinantal-volume residual (squared sine to earlier span).
    The first entry is 1.0 (the first sample is all-novel)."""
    if info_metric == "vendi":
        return vendi_novelties(sim)
    if info_metric == "dpp":
        return dpp_novelties(sim)
    raise ValueError(f"unknown info_metric {info_metric!r}; choose from {INFO_METRICS}")


def task_utility(sim, samples: list[dict], patience: float,
                 info_metric: str = DEFAULT_INFO_METRIC,
                 quality_mode: str = DEFAULT_QUALITY_MODE) -> float:
    """Per-task patience-weighted new-information utility.

    A user reads the samples in decode order, continuing to the next only with
    probability `patience` (p), so a sample at decode position i (0-based) is
    reached with weight p**i. `info_metric` scores each sample's novelty vs. the
    earlier ones (see `sample_infos`); `quality_mode` says how validity gates the
    sum:

    - "valuable" (ablation): novelty is scored over ONLY the final-1 samples — the
      same subset distinct_<k> clusters — and each is weighted by p**(its
      *original* decode position). Invalid samples are dropped (they neither
      contribute nor block) but still cost the valuable samples after them their
      extra discount. utility = Σ_j p**(pos_j) · novelty_j over valuable j.

    - "hardcut" (default): novelty is scored over ALL samples in decode order and
      summed with weight p**i, but a bad sample (final_score != 1) exhausts
      patience instantly — it and every later sample contribute 0 and iteration
      stops. A bad first sample yields 0. This is the paper protocol.
    """
    if quality_mode == "valuable":
        valuable = final_1_indices(samples)
        if not valuable:
            return 0.0
        sub_sim = sim[np.ix_(valuable, valuable)]
        infos = sample_infos(sub_sim, info_metric)
        return sum((patience ** valuable[j]) * infos[j] for j in range(len(valuable)))
    if quality_mode == "hardcut":
        infos = sample_infos(sim, info_metric)
        utility = 0.0
        for i in range(len(samples)):
            if samples[i].get("final_score") != 1:
                break  # bad sample: patience -> 0; this and all later samples are 0
            utility += (patience ** i) * infos[i]
        return utility
    raise ValueError(f"unknown quality_mode {quality_mode!r}; choose from {QUALITY_MODES}")


# ==================== Score statistics ====================


def score_1_pct(samples: list[dict], score_key: str) -> float:
    """Percentage of samples whose `score_key` is exactly 1, rounded to one
    decimal. Any other value (0, legacy 2, -1, missing) is not qualified."""
    total = max(len(samples), 1)
    return round(sum(1 for s in samples if s.get(score_key) == 1) / total * 100, 1)


# ==================== Evaluation metrics ====================


def avg_matrix_mean_similarity(output_dir: str | Path) -> float:
    """"Avg-Matrix Mean Similarity": upper-triangle mean (diagonal excluded,
    each unordered pair counted once) of the element-wise average of all
    per-task cosine-similarity matrices."""
    avg = average_similarity_matrix(output_dir)
    return round(upper_tri_mean(avg), 4) if avg.size else 0.0


def avg_distinct_k(
    output_dir: str | Path,
    threshold: float = DEFAULT_CLUSTER_THRESHOLD,
) -> float:
    """"distinct_<k>": mean per-task count of distinct style clusters among the
    final-1 samples at `threshold` (cf. cluster_by_similarity). `k` is the
    per-task sample count; the value is how many distinct styles those final-1
    samples fall into."""
    per_task_sizes = per_task_style_cluster_sizes(output_dir, threshold)
    if not per_task_sizes:
        return 0.0
    return round(sum(len(s) for s in per_task_sizes) / len(per_task_sizes), 2)


def avg_utility_k(
    output_dir: str | Path,
    patience: float = DEFAULT_USER_PATIENCE,
    info_metric: str = DEFAULT_INFO_METRIC,
    quality_mode: str = DEFAULT_QUALITY_MODE,
) -> float:
    """"utility_<k>": mean per-task patience-weighted new-information utility
    (cf. `task_utility`), scoring each sample's novelty with `info_metric`
    (default "vendi": marginal Vendi / effective new distinct styles) and gating
    by validity per `quality_mode` (default "hardcut"). `k` is the per-task
    sample count. Both axes reuse the disk-cached cosine-similarity matrices."""
    task_files = list_task_files(output_dir)
    if not task_files:
        return 0.0
    total = 0.0
    for tp in task_files:
        task = load_task(tp)
        sim = task_similarity(tp)[0]
        total += task_utility(sim, task.get("samples", []),
                              patience, info_metric, quality_mode)
    return round(total / len(task_files), 4)


def avg_score_1_pct(output_dir: str | Path, score_key: str) -> float:
    """Macro average (each task weighted equally) of the per-task percentage
    of samples whose `score_key` is exactly 1."""
    pcts = [score_1_pct(load_task(tp).get("samples", []), score_key)
            for tp in list_task_files(output_dir)]
    if not pcts:
        return 0.0
    return round(sum(pcts) / len(pcts), 1)


def final_ratio(output_dir: str | Path) -> float:
    """"final_ratio": macro-average per-task percentage of final-1 samples."""
    return avg_score_1_pct(output_dir, "final_score")


def valid_ratio(output_dir: str | Path) -> float:
    """"valid_ratio": macro-average per-task percentage of valid-1 samples."""
    return avg_score_1_pct(output_dir, "valid_score")


def compliance_ratio(output_dir: str | Path) -> float:
    """"compliance_ratio": macro-average per-task percentage of compliance-1 samples."""
    return avg_score_1_pct(output_dir, "compliance_score")


def evaluate_all(
    output_dir: str | Path,
    cluster_threshold: float = DEFAULT_CLUSTER_THRESHOLD,
    patience: float = DEFAULT_USER_PATIENCE,
    info_metric: str = DEFAULT_INFO_METRIC,
    quality_mode: str = DEFAULT_QUALITY_MODE,
) -> dict:
    """All dashboard metrics of one output folder in one dict.

    The style-count metric is keyed `distinct_<k>`, where `k` is the per-task
    sample count (`per_task_sample_count`) — e.g. `distinct_32` for 32-sample
    decoding. Only the valuable (final-1) samples enter the clustering, so the
    value is the mean number of distinct styles found among the final-1 samples,
    out of the `k` originally decoded.

    The utility metric is keyed `utility_<k>` (same `k`): the mean per-task
    patience-weighted *new information* a user accrues reading the `k` samples in
    order. Per-sample novelty is scored by `info_metric` (default "vendi":
    marginal Vendi / effective new distinct styles) and gated by validity per
    `quality_mode` (default "hardcut"). See `avg_utility_k`."""
    tasks = list_task_files(output_dir)
    if not tasks:
        raise ValueError(f"No task_*.json files in {output_dir}")
    k = per_task_sample_count(output_dir)
    for path in tasks:
        task = load_task(path)
        samples = task["samples"]
        expected = task.get("config", {}).get("num_samples", k)
        if not k or len(samples) != k or expected != k:
            raise ValueError(f"{path}: found {len(samples)} outputs, expected {expected}; "
                             "all tasks must have the same complete output budget.")
        for sample in samples:
            if sample.get("valid_score") == -1 or (
                sample.get("valid_score") == 1 and sample.get("compliance_score") == -1
            ):
                raise ValueError(f"{path}: unfinished judgment for sample {sample.get('sample_index')}")
    return {
        "avg_matrix_mean_similarity": avg_matrix_mean_similarity(output_dir),
        f"distinct_{k}": avg_distinct_k(output_dir, cluster_threshold),
        f"utility_{k}": avg_utility_k(output_dir, patience, info_metric, quality_mode=quality_mode),
        "final_ratio": final_ratio(output_dir),
        "valid_ratio": valid_ratio(output_dir),
        "compliance_ratio": compliance_ratio(output_dir),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Dashboard evaluation metrics of one experiment output folder.")
    parser.add_argument(
        "output_dir",
        help="folder containing the task_*.json files, e.g. _history/<experiment>")
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_CLUSTER_THRESHOLD,
        help="style-clustering similarity threshold (default: %(default)s)")
    parser.add_argument(
        "--patience", type=float, default=DEFAULT_USER_PATIENCE,
        help="utility_<k> user patience p, probability of reading the next "
             "sample (default: %(default)s)")
    parser.add_argument(
        "--info-metric", choices=INFO_METRICS, default=DEFAULT_INFO_METRIC,
        help="how utility_<k> scores per-sample new information: vendi = marginal "
             "Vendi (effective new distinct styles); dpp = determinantal-volume "
             "residual (default: %(default)s)")
    parser.add_argument(
        "--quality-mode", choices=QUALITY_MODES, default=DEFAULT_QUALITY_MODE,
        help="how utility_<k> gates novelty by validity: valuable = novelty over "
             "the final-1 subset, discounted by decode position; hardcut = paper "
             "zero-from-first-bad-sample (default: %(default)s)")
    cli = parser.parse_args()

    metrics = evaluate_all(cli.output_dir, cli.threshold, cli.patience,
                           cli.info_metric, cli.quality_mode)
    for name, value in metrics.items():
        print(f"{name}: {value}")
