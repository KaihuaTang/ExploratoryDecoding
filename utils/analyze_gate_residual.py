"""
analyze_gate_residual.py - does the quality gate's PCA reconstruction residual actually
predict judged degeneracy? (Paper Appendix A item 13, second half.)

scripts/qwen3_persona/explore_sampling.py's quality gate (quality_filter_select /
quality_topk_indices, score_method="recon") ranks sampled style vectors by their
reconstruction residual against the ANCHOR styles' top-`pca_dim` PCA subspace: styles far
off the anchor manifold are assumed to condition degenerate answers. This script tests
that assumption POST HOC on a finished explore_sampling run:

  1. Reload the anchor styles from the explore_training source folder (READ-ONLY; the
     same pooling as explore_sampling.load_source_styles -- flattened per-persona `style`
     blocks, degenerate checkpoints with num_train_examples == 0 skipped).
  2. Refit the gate's PCA exactly (d = min(pca_dim, n_anchors - 1, D); sklearn PCA, no
     whitening, mean-centering internal to PCA; random_state = --seed, the gate's SEED=42)
     and compute the residual eps(u) = ||u - PCA^-1(PCA(u))||_2 for every explored soft
     prompt in <run_dir>/soft_prompts/sample_*.pt (the bare "style" component -- the space
     the gate scored).
  3. From <run_dir>/task_*.json, pool each explored prompt's judged outcomes across ALL
     task instances via the sample -> soft-prompt link (sample["soft_prompt_path"], with
     statistics.pregenerated_soft_prompts[sample_index - 1] as fallback) and compute
     valid_rate / compliance_rate / final_rate over the scores in {0, 1} (API failures,
     score -1, are excluded).
  4. Report Pearson and Spearman correlations (residual vs final_rate, residual vs
     valid_rate; scipy.stats when importable, otherwise a manual average-rank fallback),
     write the per-prompt table + correlations to --out, and print a summary table
     sorted by residual.

A NEGATIVE correlation (higher residual -> lower judged quality) supports the gate.
CPU-only: all tensors are loaded with map_location="cpu"; no model is touched.

Usage:
    conda activate vlm
    python utils/analyze_gate_residual.py \
        --run_dir _history_qwen3_persona/_test/explore_sampling_persona_t1p095k100 \
        --source_dir _history_qwen3_persona/explore_training_K2_nvt8

    # Non-default gate dimensionality
    python utils/analyze_gate_residual.py --run_dir <run> --source_dir <src> --pca_dim 32
"""

import os
import sys
import json
import glob
import argparse

import numpy as np

# Ensure project root is importable (utils/ is one level below the repo root).
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ==================== Configuration ====================
# Mirrors scripts/qwen3_persona/explore_sampling.py's quality gate (score_method="recon").
DEFAULT_PCA_DIM = 16          # explore_sampling --quality_pca_dim default
DEFAULT_SEED = 42             # explore_sampling SEED (the PCA's random_state)
SOFT_PROMPT_SUBDIR = "soft_prompts"          # sampled prompts live next to the task jsons
OUT_BASENAME = "gate_residual_analysis.json"


# ==================== Anchor styles & gate PCA ====================


def load_anchor_styles(source_dir):
    """
    Pool the anchor `style` tensors from an explore_training output folder, EXACTLY like
    explore_sampling.load_source_styles builds its sampling matrix X: one flattened style
    block per soft_prompt_*.pt, skipping degenerate checkpoints (num_train_examples == 0).
    Returns (X [n_anchors, nvt*hidden] float64, (nvt, hidden), num_degenerate).
    """
    import torch

    files = sorted(glob.glob(os.path.join(source_dir, "soft_prompt_*.pt")))
    if not files:
        raise FileNotFoundError(
            f"No soft_prompt_*.pt found in {source_dir}. Point --source_dir at an "
            f"explore_training output folder (the run's sampling source).")

    rows = []
    nvt = hidden = None
    num_degenerate = 0
    for fp in files:
        data = torch.load(fp, map_location="cpu")
        if data.get("num_train_examples") == 0:  # untrained / degenerate persona
            num_degenerate += 1
            continue
        if "style" not in data:
            raise KeyError(f"{fp} has no 'style' component -- is this an explore_training checkpoint?")
        style = data["style"].float()
        if nvt is None:
            nvt, hidden = style.shape
        elif tuple(style.shape) != (nvt, hidden):
            raise ValueError(f"{fp} style shape {tuple(style.shape)}, expected {(nvt, hidden)}")
        rows.append(style.reshape(-1).numpy())

    if not rows:
        raise RuntimeError(f"All anchor checkpoints in {source_dir} are degenerate.")
    if num_degenerate:
        print(f"[Main] Skipped {num_degenerate} degenerate anchor checkpoints.")

    X = np.stack(rows, axis=0).astype(np.float64)
    print(f"load_anchor_styles ===> anchors: {X.shape[0]}  X: {X.shape}  style [{nvt}, {hidden}]")
    return X, (nvt, hidden), num_degenerate


def fit_gate_pca(X, pca_dim, seed):
    """The gate's PCA, verbatim from explore_sampling.quality_topk_indices /
    quality_filter_select (score_method="recon"): d = min(pca_dim, n-1, D), plain sklearn
    PCA (no whitening; centering is internal), random_state = seed."""
    from sklearn.decomposition import PCA

    n, D = X.shape
    d = min(pca_dim, n - 1, D)
    pca = PCA(n_components=d, random_state=seed).fit(X)
    return pca, d


def gate_residual(pca, U):
    """eps(u) = ||u - PCA^-1(PCA(u))||_2 per row -- the magnitude whose NEGATIVE is the
    gate's quality score (cand_score = -np.linalg.norm(candidates - inverse_transform))."""
    C = pca.transform(U)
    return np.linalg.norm(U - pca.inverse_transform(C), axis=1)


# ==================== Explored prompts & judged rates ====================


def load_explored_styles(run_dir, expected_shape):
    """Load every sampled soft prompt's bare "style" from <run_dir>/soft_prompts/sample_*.pt
    (the space the gate scored, NOT the assembled cat([begin, style, end])). Returns
    (files [basename], U [M, nvt*hidden] float64)."""
    import torch

    sp_dir = os.path.join(run_dir, SOFT_PROMPT_SUBDIR)
    paths = sorted(glob.glob(os.path.join(sp_dir, "sample_*.pt")))
    if not paths:
        raise FileNotFoundError(f"No sample_*.pt found in {sp_dir} -- is --run_dir an "
                                f"explore_sampling output folder?")

    files, rows = [], []
    for fp in paths:
        data = torch.load(fp, map_location="cpu")
        style = data["style"].float()
        if tuple(style.shape) != tuple(expected_shape):
            raise ValueError(f"{fp} style shape {tuple(style.shape)} != anchors' {tuple(expected_shape)} "
                             f"-- run and source folder do not match.")
        files.append(os.path.basename(fp))
        rows.append(style.reshape(-1).numpy())
    U = np.stack(rows, axis=0).astype(np.float64)
    print(f"load_explored_styles ===> explored prompts: {len(files)}  U: {U.shape}")
    return files, U


def collect_judged_rates(run_dir, sp_files):
    """
    Pool the judge outcomes per explored soft prompt across ALL task_*.json instances
    (val replicas included -- every task file is one independent instance). The
    sample -> prompt link is sample["soft_prompt_path"] (basename of its sample_XXX.pt);
    for legacy files without it, fall back to
    statistics.pregenerated_soft_prompts[sample_index - 1] (sample_index is 1-based).
    Only scores in {0, 1} count as judged; -1 (API failure) is excluded.
    Returns ({basename: {"valid": [...], "compliance": [...], "final": [...]}}, num_task_files).
    """
    task_files = sorted(glob.glob(os.path.join(run_dir, "task_*.json")))
    if not task_files:
        raise FileNotFoundError(f"No task_*.json found in {run_dir}")
    known = set(sp_files)

    scores = {f: {"valid": [], "compliance": [], "final": []} for f in sp_files}
    num_unmapped = 0
    for fp in task_files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        pregenerated = data.get("statistics", {}).get("pregenerated_soft_prompts", [])
        for sample in data.get("samples", []):
            sp = sample.get("soft_prompt_path")
            if sp is None:
                idx = sample.get("sample_index")  # 1-based pool position
                if isinstance(idx, int) and 1 <= idx <= len(pregenerated):
                    sp = pregenerated[idx - 1]
            if sp not in known:
                num_unmapped += 1
                continue
            for key, field in (("valid", "valid_score"), ("compliance", "compliance_score"),
                               ("final", "final_score")):
                s = sample.get(field, -1)
                if s in (0, 1):
                    scores[sp][key].append(int(s))
    if num_unmapped:
        print(f"[Main] WARNING: {num_unmapped} task samples could not be mapped to a "
              f"soft_prompts/sample_*.pt file; excluded.")
    return scores, len(task_files)


# ==================== Correlations ====================


def _pearson_manual(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return None
    xc, yc = x - x.mean(), y - y.mean()
    denom = float(np.sqrt((xc ** 2).sum() * (yc ** 2).sum()))
    if denom == 0.0:
        return None
    return float((xc * yc).sum() / denom)


def _average_ranks(a):
    """Average ranks (1-based) with ties sharing their mean rank -- the standard Spearman
    tie handling."""
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def correlate(x, y):
    """{"pearson", "pearson_p", "spearman", "spearman_p", "n"} for paired vectors; scipy
    when importable (with p-values), otherwise the manual fallback (p-values None). NaN
    (constant input) is reported as None so the JSON stays standard-compliant."""
    result = {"n": len(x)}
    try:
        from scipy.stats import pearsonr, spearmanr

        def _clean(v):
            v = float(v)
            return None if np.isnan(v) else v

        if len(x) < 2:
            result.update({"pearson": None, "pearson_p": None, "spearman": None, "spearman_p": None})
            return result
        pr = pearsonr(x, y)
        sr = spearmanr(x, y)
        result.update({"pearson": _clean(pr[0]), "pearson_p": _clean(pr[1]),
                       "spearman": _clean(sr.correlation), "spearman_p": _clean(sr.pvalue),
                       "backend": "scipy"})
    except ImportError:
        result.update({"pearson": _pearson_manual(x, y), "pearson_p": None,
                       "spearman": (_pearson_manual(_average_ranks(x), _average_ranks(y))
                                    if len(x) >= 2 else None),
                       "spearman_p": None, "backend": "manual"})
    return result


# ==================== Main Logic ====================


def run_analysis(run_dir, source_dir, pca_dim, seed, out_path):
    print("=" * 60)
    print("Gate-Residual Analysis (quality gate PCA recon vs judged rates)")
    print("=" * 60)
    print(f"  Run dir:    {run_dir}")
    print(f"  Source dir: {source_dir}")
    print(f"  PCA dim: {pca_dim}  seed: {seed}")
    print("=" * 60)

    # 1-2. Anchors -> gate PCA -> residual of every explored prompt.
    X, style_shape, num_degenerate = load_anchor_styles(source_dir)
    pca, effective_dim = fit_gate_pca(X, pca_dim, seed)
    sp_files, U = load_explored_styles(run_dir, style_shape)
    residuals = gate_residual(pca, U)
    anchor_residuals = gate_residual(pca, X)  # context: what "on-manifold" looks like

    # 3. Judged rates per explored prompt across all task instances.
    scores, num_task_files = collect_judged_rates(run_dir, sp_files)

    def _rate(vals):
        return round(float(np.mean(vals)), 4) if vals else None

    prompts = []
    for i, sp in enumerate(sp_files):
        s = scores[sp]
        prompts.append({
            "sample_file": sp,
            "residual": round(float(residuals[i]), 6),
            "n_judged": len(s["final"]),           # samples with final_score in {0, 1}
            "valid_rate": _rate(s["valid"]),
            "final_rate": _rate(s["final"]),
            "compliance_rate": _rate(s["compliance"]),
            "n_valid_judged": len(s["valid"]),
            "n_compliance_judged": len(s["compliance"]),
        })

    # 4. Correlations over the prompts where the rate is defined.
    final_pairs = [(p["residual"], p["final_rate"]) for p in prompts if p["final_rate"] is not None]
    valid_pairs = [(p["residual"], p["valid_rate"]) for p in prompts if p["valid_rate"] is not None]
    correlations = {
        "residual_vs_final_rate": correlate([a for a, _ in final_pairs], [b for _, b in final_pairs]),
        "residual_vs_valid_rate": correlate([a for a, _ in valid_pairs], [b for _, b in valid_pairs]),
    }

    output = {
        "config": {
            "run_dir": os.path.abspath(run_dir),
            "source_dir": os.path.abspath(source_dir),
            "pca_dim": pca_dim,
            "effective_pca_dim": effective_dim,
            "seed": seed,
            "num_anchors": int(X.shape[0]),
            "num_degenerate_skipped": num_degenerate,
            "style_shape": list(style_shape),
            "num_explored_prompts": len(sp_files),
            "num_task_files": num_task_files,
            "anchor_residual_mean": round(float(anchor_residuals.mean()), 6),
            "anchor_residual_max": round(float(anchor_residuals.max()), 6),
        },
        "prompts": prompts,
        "correlations": correlations,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    # Printed summary, sorted by residual (most on-manifold first).
    print(f"\nAnchor residual (context): mean {anchor_residuals.mean():.3f}  "
          f"max {anchor_residuals.max():.3f}  (explored range "
          f"{residuals.min():.3f} - {residuals.max():.3f})")
    print("\nPer-prompt judged rates, sorted by gate residual:")
    print("-" * 78)
    print(f"{'sample_file':<16} {'residual':>10} {'n_judged':>8} {'valid':>7} {'compl':>7} {'final':>7}")
    print("-" * 78)
    for p in sorted(prompts, key=lambda q: q["residual"]):
        fmt = lambda r: f"{r:7.3f}" if r is not None else "      -"
        print(f"{p['sample_file']:<16} {p['residual']:>10.3f} {p['n_judged']:>8} "
              f"{fmt(p['valid_rate'])} {fmt(p['compliance_rate'])} {fmt(p['final_rate'])}")
    print("-" * 78)
    for name, c in correlations.items():
        def show(v, pv):
            if v is None:
                return "n/a"
            return f"{v:+.4f}" + (f" (p={pv:.3g})" if pv is not None else "")
        print(f"  {name}: pearson {show(c['pearson'], c['pearson_p'])}  "
              f"spearman {show(c['spearman'], c['spearman_p'])}  [n={c['n']}]")
    print(f"\nSaved to: {out_path}")
    print("=" * 60)
    return output


def parse_args():
    parser = argparse.ArgumentParser(
        description="Correlate the quality gate's PCA reconstruction residual with judged "
                    "degeneracy on a finished explore_sampling run (Appendix A item 13). "
                    "CPU-only; no model is loaded.")
    parser.add_argument("--run_dir", type=str, required=True,
                        help="explore_sampling output folder (has task_*.json and soft_prompts/)")
    parser.add_argument("--source_dir", type=str, required=True,
                        help="Anchor checkpoint folder the run sampled from, e.g. "
                             "_history_qwen3_persona/explore_training_K2_nvt8")
    parser.add_argument("--pca_dim", type=int, default=DEFAULT_PCA_DIM,
                        help=f"Gate PCA dim (explore_sampling --quality_pca_dim; default: {DEFAULT_PCA_DIM})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"PCA random_state, matching the gate's SEED (default: {DEFAULT_SEED})")
    parser.add_argument("--out", type=str, default=None,
                        help=f"Output JSON path (default: <run_dir>/{OUT_BASENAME})")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not os.path.isdir(args.run_dir):
        raise FileNotFoundError(f"--run_dir does not exist: {args.run_dir}")
    if not os.path.isdir(args.source_dir):
        raise FileNotFoundError(f"--source_dir does not exist: {args.source_dir}")
    out_path = args.out or os.path.join(args.run_dir, OUT_BASENAME)
    run_analysis(run_dir=args.run_dir, source_dir=args.source_dir,
                 pca_dim=args.pca_dim, seed=args.seed, out_path=out_path)
