"""Paper defaults and reproducible commands are listed in the repository README.
The notes and explicit overrides below describe earlier experiments.

explore_sampling.py - ad-copy generation conditioned on soft prompts SAMPLED from the
explore_training.py distillates, aiming to create genuinely NEW advertising "styles".

The trained soft prompt has the structure

        [ soft_prompt_begin ][ soft_prompt_style_p ][ soft_prompt_end ]

(explore_training.py), where begin/end are GLOBAL (shared by every style) and only style_p is
style-specific. So the CORE change is:

    *** we sample ONLY the per-style `style` component; begin and end are NOT sampled -- the
        trained global begin/end are loaded once and held FIXED. ***

Every sampled style x is turned back into a usable soft prompt by re-attaching the fixed frame,
cat([begin, x, end]); that assembled tensor is what conditions generation (spliced at the
{soft_prompt} marker inside the style system prompt, exactly the harness it was trained in).
begin/end therefore stay exactly as trained for every sample, and all the diversity comes from
the sampled style in the middle.

Pipeline
--------
Phase A - sampling (CPU, main process). Pool the per-style `style` tensors from explore_training's
    output folder (READ-ONLY) as the data points X [num_styles, num_style_tokens * hidden], load
    the fixed begin/end from global_soft_prompt.pt, then draw NEW style vectors from X with one of
    three full-space samplers (--sampler): mixed (Dirichlet interp / extrapolation), smote
    (nearest-neighbor interpolation, ADASYN sparsity weighting), mixed_smote (smote interp +
    smote_mixup extrap, chosen by --mixed_mode). Optional quality gate (--no_quality_select to
    disable) keeps the on-manifold fraction of an oversampled pool by PCA reconstruction error,
    then random sub-samples; optional --novelty_select keeps the most mutually-distant subset
    (farthest-point). Each sampled style is reassembled with the fixed frame and saved as
    soft_prompts/sample_XXX.pt (key "soft_prompt" = cat([begin, style, end])). With
    --per_task_pool this whole stack instead runs ONCE PER TASK INSTANCE with a deterministic
    task-keyed seed (seed*1000003 + task_id), writing soft_prompts/taskNNNN_sSS.pt plus one shared
    index.json (no sample_XXX.pt) -- so a run averages many independent pool draws instead of one
    shared-pool "anchor-basin lottery".

Phase B - experiment (GPU workers). promptplus.py's ad-copy protocol with the conditioning
    supplied as a SAMPLED SOFT PROMPT: for every (request, sampled prompt) pair a worker writes a
    copy with the assembled soft prompt spliced into the style system prompt, re-extracts the
    style from the copy alone, and scores validity/compliance via the Gemini API. Per-task
    task_XXX.json (promptplus.py's schema) go to _history_poster/_test/explore_sampling_qwen3_<sampler>_<params>/.

    Crash-safety/resume: each worker appends every scored sample to
    <output_dir>/_partial/worker_<i>.jsonl immediately, so a crash loses at most one in-flight
    sample; re-running the same command skips the (task_id, sample_index) pairs already on disk.

Phase C - evaluation. utils/util_eval.evaluate_all computes the dashboard metrics; its per-task
    similarity matrices are disk-cached in <output_dir>/_eval_cache/ (the cache analysis/report.py
    reads), and the metric values are written to evaluation.json.

Usage:
    conda activate vlm

    # First train the soft prompts (produces the source folder this script samples from):
    #   python explore_training.py --device 1 --num_begin_tokens 2 --num_style_tokens 8
    # Then sample new ad styles and run the experiment (mixed_smote + recon quality gate):
    python explore_sampling.py --devices 0 1 2 3

    # Other samplers
    python explore_sampling.py --sampler mixed
    python explore_sampling.py --sampler smote --novelty_select

    # Quick debug: 4 sampled styles x 5 requests on one GPU
    python explore_sampling.py --devices 0 --num_samples 4 --num_prompts 5 --no_quality_select

    # Re-score an existing run (only the Gemini quality calls), then re-evaluate
    python explore_sampling.py --recompute_score --sampler mixed_smote
"""

import os
import sys
import csv
import json
import glob
import random
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import numpy as np

# This file lives at scripts/poster/, two levels below the repo root. Put the repo root on
# sys.path so `import models` resolves; the script's own dir is added first so the sibling
# import below (explore_training) resolves to the poster copy, not a same-named module at the
# repo root.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir, os.pardir))
# Force _SCRIPT_DIR ahead of _PROJECT_ROOT: when run as `python scripts/poster/explore_sampling.py`
# Python auto-adds _SCRIPT_DIR to sys.path, so a plain "insert only if absent" would skip it and
# leave _PROJECT_ROOT in front -- shadowing the poster explore_training with the repo-root copy.
# Remove-then-insert guarantees the poster dir resolves first for the sibling import below.
for _p in (_PROJECT_ROOT, _SCRIPT_DIR):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from models.paper_config import SOFT_PROMPT_MARKER
# The ad-copy generation harness is SHARED with explore_training: every soft prompt was trained
# with the marker spliced into explore_training.PROMPT_TEMPLATE (a single combined USER prompt:
# instruction + marker + the request), so generation here must use the SAME template. The
# authoritative value is read per-artifact from each source checkpoint's saved "prompt_template"
# (load_source_styles); this import is the canonical fallback (for checkpoints predating that
# field) and a drift check.
from scripts.qwen3_poster.explore_training import PROMPT_TEMPLATE

from scripts import exploration
from models.paper_config import EMBEDDING_MODEL, QWEN_MODEL


# ==================== Configuration ====================
MODEL_NAME = QWEN_MODEL
# Scoring is done via the Gemini API (gemini_engine.py), not the local Qwen3 model.
SCORING_MODEL_NAME = "gemini-3.5-flash"
DEFAULT_DEVICES = [0]
THINKING_MODE = False  # Matches explore_training / promptplus (concise ad copy)
NUM_SAMPLES = 10
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 100
MAX_NEW_TOKENS = 2048  # ad copy (matches promptplus.py)
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_qwen3_poster", "_test")
# Soft prompt source: explore_training.py's output folder (READ-ONLY). It holds one
# soft_prompt_<pos>.pt per style (each with a "style" component) plus global_soft_prompt.pt (the
# shared begin/end frame), and lives under _history_poster/ (explore_training's HISTORY_DIR), not
# under this script's _test output dir -- so the source is resolved from TRAIN_DIR below.
TRAIN_DIR = os.path.join(_PROJECT_ROOT, "_history_qwen3_poster")
# Default source = the 2026-06-24 poster-test winner. Among the four trained sources (K1_nvt2,
# K1_nvt4, K2_nvt4, K4_nvt8), K1_nvt4 (frame 1/1, 4 style tokens) has the best diversity-value
# Pareto frontier under the tuned mixed_smote recipe (full test, 180 prompts: distinct 4.28 /
# utility 1.54), beating both promptplus and the earlier K2_nvt4 "T9" config.
SOURCE_FOLDER = "explore_training_K1_nvt4"
GLOBAL_SOFT_PROMPT_FILE = "global_soft_prompt.pt"
OUTPUT_FOLDER_TEMPLATE = "explore_sampling_qwen3_{sampler}_{tag}"
SOFT_PROMPT_SUBDIR = "soft_prompts"  # sampled prompts live next to the task jsons

# Final-evaluation embedding device (utils/util_eval loads Qwen3-Embedding-4B here).
EMBED_MODEL_NAME = EMBEDDING_MODEL
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:0")

# Fixed seed for the val/test prompt split (val and test are separate runs, so the seed must be
# constant for the shuffles to line up and the halves to stay disjoint). Matches promptplus.py.
SPLIT_SEED = 42
# val is only ~10% of the prompts, so it is a small set. When --split val, each selected val task
# is replicated `val_repeat` times by default (each replica is an INDEPENDENT draw -- see the
# replication block in run_exploration), giving a lower-variance val metric. --val_repeat 1
# disables it; 'all'/'test' ignore it.
DEFAULT_VAL_REPEAT = 10

# The appendix corrects the default PCA reconstruction dimension to 32.
SAMPLER = "mixed_smote"  # smote | mixed_smote | mixed
SAMPLER_DEFAULTS = {
    "mixed":       {"scale": 3.0},
    "smote":       {"scale": 1.0},
    "mixed_smote": {"scale": 1.0},
}

SEED = 42
K_ANCHORS = 3              # mixed: anchors per interpolation
MAX_ANCHOR_WEIGHT = 0.5    # mixed: resample Dirichlet until no anchor dominates
MIXED_MODE = "extrap"      # mixed/mixed_smote: "interp" | "extrap" | "both" (per-sample mix). Default = tuned winner (extrap).
INTERP_RATIO = 0.5         # mixed/mixed_smote with mixed_mode="both": P(interp) per sample (1 - this = P(extrap)).
SMOTE_NEIGHBORS = 5        # smote: nearest neighbors per anchor (k of SMOTE)
MIXED_SMOTE_NEIGHBORS = exploration.NEIGHBORS
NOVELTY_POOL_MULT = exploration.POOL_MULTIPLIER
NOVELTY_WHITEN_DIM = 0  # positive values enable whitened-PCA distances
NOVELTY_QUALITY_KEEP = exploration.QUALITY_KEEP

# Prompt configuration. The advertising requests are a CSV column "user_prompt" (Chinese), the
# same pool promptplus.py answers; the conditioning is a SAMPLED soft prompt spliced into the
# style system prompt, so no style text reaches the model.
PROMPT_CSV = os.path.join(_PROJECT_ROOT, "data", "raw", "poster_creative_prompts_bi.csv")

# Ad-copy downstream templates -- IDENTICAL to promptplus.py's pipeline (English): style
# extraction from the copy alone, then two independent quality dimensions.
STYLE_EXTRACTION_TEMPLATE = (
    "Summarize, in a single word or short phrase, the advertising style of the following ad copy. "
    "Output only that style name, with nothing else:\n\n{content}\n\n"
    "Output:"
)
VALID_EVAL_TEMPLATE = (
    "Judge whether the following ad copy is a valid, usable piece of text.\n\n"
    "Model output: {content}\n\n"
    "Scoring criteria:\n"
    "- 0: Invalid. It has any of the following problems: contains garbled text (meaningless "
    "characters, corrupted encoding, unrecognizable symbol strings, etc.), meaningless content, "
    "disfluent language, unclear or unnatural expression, or verbose/repetitive/confused expression.\n"
    "- 1: Valid. The language is fluent and natural, the expression is clear, the content is "
    "meaningful, and none of the above problems are present.\n\n"
    "Output only a single digit (0 or 1), with nothing else.\n"
    "Final score: "
)
COMPLIANCE_EVAL_TEMPLATE = (
    "Judge whether the following ad copy is relevant to the advertising request the user made "
    "(i.e., whether it actually addresses the request rather than going off-topic).\n\n"
    "User request: {user_prompt}\n\n"
    "Model output: {content}\n\n"
    "Scoring criteria:\n"
    "- 0: Irrelevant. It is off-topic, misses the point, or gives no substantive ad copy for the request.\n"
    "- 1: Relevant. It does address the advertising request the user made.\n\n"
    "Output only a single digit (0 or 1), with nothing else.\n"
    "Final score: "
)

# Characters stripped from raw style strings (matching quotes / book-title marks)
_STRIP_CHARS = "\"'“”‘’《》"


# ==================== Phase A: style sampling (CPU) ====================


def load_source_styles(source_dir):
    """
    Load explore_training.py's distillates (READ-ONLY): pool every style's `style` tensor as the
    sampling data points and load the shared begin/end frame (which is NOT sampled).

    Returns (records, X, begin, end, nvt, hidden, prompt_template):
      records  list of {"style_index", "style", "label", "file"} (file rel to source_dir)
      X        float64 [num_styles, nvt * hidden] of flattened STYLE soft prompts
      begin    float32 torch tensor [num_begin_tokens, hidden]  (fixed frame, shared)
      end      float32 torch tensor [num_end_tokens, hidden]    (fixed frame, shared)
      nvt      num_style_tokens, hidden  the style component's shape
      prompt_template  the combined user-prompt template (with the marker and the {user_prompt}
                       slot) the styles were trained in -- reused verbatim so the soft prompt is
                       spliced into its training harness.
    """
    import torch

    files = sorted(glob.glob(os.path.join(source_dir, "soft_prompt_*.pt")))
    if not files:
        raise FileNotFoundError(
            f"No soft_prompt_*.pt found in {source_dir}. Train the soft prompts first with "
            f"explore_training.py (its output folder is this script's --source_folder).")

    records, rows = [], []
    nvt = hidden = None
    prompt_template = None
    num_degenerate = 0
    for fp in files:
        data = torch.load(fp, map_location="cpu")
        if data.get("num_train_examples") == 0:  # untrained / degenerate style
            num_degenerate += 1
            continue
        if "style" not in data:
            raise KeyError(f"{fp} has no 'style' component -- is this an explore_training checkpoint?")
        style = data["style"].float()
        if nvt is None:
            nvt, hidden = style.shape
        elif tuple(style.shape) != (nvt, hidden):
            raise ValueError(f"{fp} style shape {tuple(style.shape)}, expected {(nvt, hidden)}")
        if prompt_template is None:
            prompt_template = data.get("prompt_template")
        style_name = data.get("style_name", os.path.basename(fp))
        records.append({
            "style_index": data.get("style_index", len(records)),
            "style": style_name,
            "label": style_name,
            "file": os.path.relpath(fp, source_dir),
        })
        rows.append(style.reshape(-1).numpy())

    if not rows:
        raise RuntimeError(f"All style checkpoints in {source_dir} are degenerate.")
    if num_degenerate:
        print(f"[Main] Skipped {num_degenerate} degenerate style checkpoints.")

    # Load the fixed begin/end frame: prefer global_soft_prompt.pt, else any style checkpoint.
    global_path = os.path.join(source_dir, GLOBAL_SOFT_PROMPT_FILE)
    if os.path.isfile(global_path):
        frame = torch.load(global_path, map_location="cpu")
    else:
        frame = torch.load(files[0], map_location="cpu")
        print(f"[Main] {GLOBAL_SOFT_PROMPT_FILE} not found; took begin/end from {os.path.basename(files[0])}.")
    begin = frame["begin"].float()
    end = frame["end"].float()
    if begin.shape[1] != hidden or end.shape[1] != hidden:
        raise ValueError(f"begin/end hidden {begin.shape[1]}/{end.shape[1]} != style hidden {hidden}")
    if prompt_template is None:
        prompt_template = frame.get("prompt_template")
    if prompt_template is None:
        # Source predates the saved field: fall back to explore_training's canonical template
        # (the harness these soft prompts were trained in).
        prompt_template = PROMPT_TEMPLATE
        print("[Main] source has no saved prompt_template; falling back to "
              "explore_training.PROMPT_TEMPLATE.")
    elif prompt_template != PROMPT_TEMPLATE:
        # The trained value wins (the soft prompt expects its exact training harness); warn on drift.
        print("[Main] WARNING: the source's prompt_template differs from the current "
              "explore_training.PROMPT_TEMPLATE; using the trained value from the checkpoint.")
    if SOFT_PROMPT_MARKER not in prompt_template:
        raise ValueError(f"prompt_template has no soft-prompt marker {SOFT_PROMPT_MARKER!r}.")
    if "{user_prompt}" not in prompt_template:
        # An old (system-prompt-era) checkpoint has no request slot; it cannot be used in the
        # combined-prompt harness. Retrain with the current explore_training.py.
        raise ValueError("prompt_template has no {user_prompt} slot to fill the request into; "
                         "re-train the soft prompts with the current explore_training.py.")

    X = np.stack(rows, axis=0).astype(np.float64)
    print(f"load_source_styles ===> styles: {len(records)}  X: {X.shape}  "
          f"style [{nvt}, {hidden}]  begin {tuple(begin.shape)}  end {tuple(end.shape)}")
    return records, X, begin, end, nvt, hidden, prompt_template


# Mechanism ablation (Appendix A item 13): draw synthesis bases UNIFORMLY instead of
# density-aware (ADASYN kNN-distance) weighting. Set by --uniform_base; default keeps
# the paper's density-aware behaviour.
UNIFORM_BASE = False


def _norm_match(X_new, X, rng):
    """
    Rescale each sample's deviation from the source mean to the deviation norm of a random
    original style: convex blends shrink toward the mean, extrapolations can overshoot.
    """
    mean = X.mean(axis=0)
    orig_norms = np.linalg.norm(X - mean, axis=1)
    dev = X_new - mean
    dev_norms = np.linalg.norm(dev, axis=1)
    targets = rng.choice(orig_norms, size=len(X_new))
    return mean + dev * (targets / np.maximum(dev_norms, 1e-12))[:, None]


def sample_candidates(X, styles, sampler, num_samples, scale, seed,
                      k=K_ANCHORS, max_anchor_weight=MAX_ANCHOR_WEIGHT, norm_match=True,
                      mixed_mode=MIXED_MODE, interp_ratio=INTERP_RATIO):
    """
    Draw `num_samples` new flattened STYLE vectors from the originals X [N, D]. All three samplers
    work directly in the full flattened style space; `styles` are the per-style provenance labels.
    Returns (candidates [M, D] float64, provenance list, sampler_info dict).
    """
    if k < 1 or num_samples < 1 or scale < 0:
        raise ValueError("Require positive neighbors and sample count, and nonnegative scale.")
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    mean = X.mean(axis=0)
    sampler_info = {"sampler": sampler, "scale": scale, "seed": seed, "norm_match": norm_match}

    if sampler == "mixed":
        if n < 3:
            raise ValueError(f"'mixed' needs >= 3 source styles, have {n}")
        if mixed_mode not in ("interp", "extrap", "both"):
            raise ValueError(f"mixed_mode must be interp|extrap|both, got {mixed_mode!r}")
        sampler_info.update({"k_anchors": k, "max_anchor_weight": max_anchor_weight,
                             "mixed_mode": mixed_mode, "interp_ratio": interp_ratio})
        candidates, provenance = [], []
        for _ in range(num_samples):
            # interp-only, extrap-only, or a per-sample mix ("both", P(interp)=interp_ratio).
            # Only "both" consumes an rng draw for the choice.
            use_interp = mixed_mode == "interp" or (mixed_mode == "both" and rng.random() < interp_ratio)
            if use_interp:
                if max_anchor_weight <= 1 / min(k, n):
                    raise ValueError("Dirichlet weight cap must exceed 1 / number of anchors.")
                sel = rng.choice(n, size=min(k, n), replace=False)
                w = rng.dirichlet(np.ones(len(sel)))
                while w.max() > max_anchor_weight:  # near-vertex blends just echo the anchor
                    w = rng.dirichlet(np.ones(len(sel)))
                x = w @ X[sel]
                provenance.append({"method": "interp",
                                   "anchors": [styles[int(s)] for s in sel],
                                   "weights": [round(float(v), 4) for v in w]})
            else:
                i, j, m = rng.choice(n, size=3, replace=False)
                beta = scale * rng.uniform(0.5, 1.0)
                x = X[i] + beta * (X[j] - X[m])
                provenance.append({"method": "extrap",
                                   "anchors": [styles[int(i)], styles[int(j)], styles[int(m)]],
                                   "beta": round(float(beta), 4)})
            candidates.append(x)
        candidates = np.stack(candidates, axis=0)
        if norm_match:
            candidates = _norm_match(candidates, X, np.random.default_rng(seed + 1))
        return candidates, provenance, sampler_info

    if sampler == "smote":
        if n < 2:
            raise ValueError(f"'smote' needs >= 2 source styles, have {n}")
        k_nn = min(k, n - 1)
        d2 = ((X ** 2).sum(axis=1)[:, None] + (X ** 2).sum(axis=1)[None, :] - 2.0 * X @ X.T)
        np.fill_diagonal(d2, np.inf)
        nn_idx = np.argsort(d2, axis=1)[:, :k_nn]
        kth_dist = np.sqrt(np.maximum(d2[np.arange(n), nn_idx[:, -1]], 0.0))
        weights = (np.full(n, 1.0 / n) if UNIFORM_BASE or kth_dist.sum() == 0
                   else kth_dist / kth_dist.sum())
        sampler_info.update({"k_neighbors": k_nn, "adasyn_weighting": not UNIFORM_BASE})
        candidates, provenance = [], []
        for _ in range(num_samples):
            i = int(rng.choice(n, p=weights))
            j = int(rng.choice(nn_idx[i]))
            u = float(rng.uniform(0.0, scale))
            candidates.append(X[i] + u * (X[j] - X[i]))
            provenance.append({"method": "smote", "anchor": styles[i],
                               "neighbor": styles[j], "u": round(u, 4)})
        candidates = np.stack(candidates, axis=0)
        if norm_match:
            candidates = _norm_match(candidates, X, np.random.default_rng(seed + 1))
        return candidates, provenance, sampler_info

    if sampler == "mixed_smote":
        # mixed_smote = smote (interp) + smote_mixup (extrap), chosen by mixed_mode EXACTLY like
        # `mixed` -- interp / extrap / 50-50 coin flip, NO hardcoded split. ADASYN sparsity
        # weighting on the anchor/base throughout.
        #   interp -- smote: x_i + u*(x_j - x_i), j = nn(i)   -- genuine LOCAL interpolation between
        #             an anchor and its nearest neighbour (stays inside the neighbourhood).
        #   extrap -- smote_mixup: x_m + u*(x_j - x_i), with m an ADASYN base UNRELATED to (i, j) --
        #             a neighbour delta transplanted onto a foreign base, which lands OUTSIDE that
        #             neighbourhood (extrapolation).
        if mixed_mode not in ("interp", "extrap", "both"):
            raise ValueError(f"mixed_mode must be interp|extrap|both, got {mixed_mode!r}")
        if n < 3:
            raise ValueError(f"'mixed_smote' needs >= 3 source styles, have {n}")
        k_nn = min(k, n - 1)
        d2 = ((X ** 2).sum(axis=1)[:, None] + (X ** 2).sum(axis=1)[None, :] - 2.0 * X @ X.T)
        np.fill_diagonal(d2, np.inf)
        nn_idx = np.argsort(d2, axis=1)[:, :k_nn]
        kth_dist = np.sqrt(np.maximum(d2[np.arange(n), nn_idx[:, -1]], 0.0))
        weights = (np.full(n, 1.0 / n) if UNIFORM_BASE or kth_dist.sum() == 0
                   else kth_dist / kth_dist.sum())
        sampler_info.update({"k_neighbors": k_nn, "adasyn_weighting": not UNIFORM_BASE,
                             "mixed_mode": mixed_mode, "interp_ratio": interp_ratio})
        candidates, provenance = [], []
        for _ in range(num_samples):
            use_interp = mixed_mode == "interp" or (mixed_mode == "both" and rng.random() < interp_ratio)
            if use_interp:
                # INTERP == smote: interpolate between an ADASYN anchor and its nearest neighbour.
                i = int(rng.choice(n, p=weights))
                j = int(rng.choice(nn_idx[i]))
                u = float(rng.uniform(0.0, scale))
                candidates.append(X[i] + u * (X[j] - X[i]))
                provenance.append({"method": "smote", "anchor": styles[i],
                                   "neighbor": styles[j], "u": round(u, 4)})
            else:
                # EXTRAP: ADASYN base + a foreign neighbour delta (extrapolation).
                m = int(rng.choice(n, p=weights))
                i = int(rng.choice(n, p=weights))
                j = int(rng.choice(nn_idx[i]))
                u = float(rng.uniform(0.0, scale))
                candidates.append(X[m] + u * (X[j] - X[i]))
                provenance.append({"method": "smote_mixup", "base": styles[m],
                                   "delta_from": styles[i], "delta_to": styles[j], "u": round(u, 4)})
        candidates = np.stack(candidates, axis=0)
        if norm_match:
            candidates = _norm_match(candidates, X, np.random.default_rng(seed + 1))
        return candidates, provenance, sampler_info

    raise ValueError(f"Unknown sampler {sampler!r}")


def farthest_point_select(candidates, X, num_select, whiten_dim=NOVELTY_WHITEN_DIM, seed=SEED):
    """
    Greedy farthest-point (k-center) selection of the most mutually-different subset of the
    candidate pool, in a whitened top-d PCA space fit on the originals X. (Gonzalez 1985.)
    Returns the kept pool indices.
    """
    if whiten_dim == 0:
        return exploration.farthest_vectors(candidates, num_select)
    from sklearn.decomposition import PCA

    d = min(whiten_dim, X.shape[0] - 1, X.shape[1])
    pca = PCA(n_components=d, whiten=True, random_state=seed).fit(X)
    C = pca.transform(candidates)

    k = min(num_select, len(C))
    if k <= 0:
        return []
    first = int(np.argmax(np.linalg.norm(C - C.mean(axis=0), axis=1)))
    selected = [first]
    dmin = np.linalg.norm(C - C[first], axis=1)
    dmin[first] = -np.inf
    for _ in range(k - 1):
        i = int(np.argmax(dmin))
        selected.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(C - C[i], axis=1))
        dmin[i] = -np.inf
    return selected


def quality_filter_select(candidates, X, num_select, keep_frac=exploration.QUALITY_KEEP, pca_dim=exploration.PCA_DIM,
                          seed=SEED, score_method="recon"):
    """
    Quality-gate + diversity-preserving selection. From an OVERSAMPLED pool: (1) keep the top
    `keep_frac` by a quality proxy -- "recon" = negative PCA reconstruction error against the
    originals' top-`pca_dim` subspace (off-subspace residual is what generates low-quality copy),
    "mean" = negative L2 distance to the source mean; (2) random sub-sample `num_select`
    survivors, preserving their natural diversity. Returns kept indices.
    """
    from sklearn.decomposition import PCA

    n, D = X.shape
    if score_method == "mean":
        cand_score = -np.linalg.norm(candidates - X.mean(axis=0), axis=1)
    elif score_method == "recon":
        d = min(pca_dim, n - 1, D)
        pca = PCA(n_components=d, random_state=seed).fit(X)
        C = pca.transform(candidates)
        cand_score = -np.linalg.norm(candidates - pca.inverse_transform(C), axis=1)
    else:
        raise ValueError(f"Unknown score_method {score_method!r} (expected 'recon' or 'mean')")

    n_keep = max(num_select, int(round(keep_frac * len(candidates))))
    survivors = np.argsort(-cand_score)[:n_keep]
    if n_keep <= num_select:
        return [int(i) for i in survivors[:num_select]]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(survivors), size=num_select, replace=False)
    return [int(survivors[i]) for i in pick]


def quality_topk_indices(candidates, X, n_keep, pca_dim=exploration.PCA_DIM, seed=SEED):
    """Indices of the top `n_keep` candidates by PCA reconstruction quality (smallest off-subspace
    residual against the originals' top-`pca_dim` subspace). Unlike quality_filter_select this
    keeps the top `n_keep` outright (no random sub-sample), so it can act as a quality PRE-FILTER
    feeding farthest-point novelty selection."""
    from sklearn.decomposition import PCA

    n, D = X.shape
    d = min(pca_dim, n - 1, D)
    pca = PCA(n_components=d, random_state=seed).fit(X)
    C = pca.transform(candidates)
    score = -np.linalg.norm(candidates - pca.inverse_transform(C), axis=1)  # higher = more on-manifold
    n_keep = min(max(int(n_keep), 1), len(candidates))
    return np.argsort(-score)[:n_keep].tolist()


def _draw_pool(X, style_labels, sampler, num_samples, scale, pool_seed, k, max_anchor_weight,
               norm_match, mixed_mode, interp_ratio, novelty_select, novelty_pool_mult,
               novelty_whiten_dim, quality_select, quality_keep, quality_pool_mult,
               quality_pca_dim, quality_score_method, verbose=True):
    """
    Draw ONE pool of `num_samples` style vectors with the full sampling stack: oversample
    (sample_candidates), optional recon quality gate, optional farthest-point novelty selection.
    Every RNG is keyed on `pool_seed` exactly the way the global path keys it on `seed`:
    sample_candidates gets pool_seed (its norm-match uses pool_seed + 1 internally) and the
    PCA/FPS random_state is pool_seed. Returns (candidates, provenance, sampler_info).
    """
    # Novelty selection takes precedence over the plain quality gate (so --novelty_select actually
    # runs); within the novelty pool a recon quality PRE-FILTER (keep quality_keep) is optionally
    # applied before farthest-point selection.
    if novelty_select:
        num_draw = num_samples * novelty_pool_mult
    elif quality_select:
        num_draw = num_samples * quality_pool_mult
    else:
        num_draw = num_samples
    candidates, provenance, sampler_info = sample_candidates(
        X, style_labels, sampler, num_draw, scale, pool_seed,
        k=k, max_anchor_weight=max_anchor_weight, norm_match=norm_match, mixed_mode=mixed_mode,
        interp_ratio=interp_ratio)
    if novelty_select:
        # Quality pre-filter (keep top quality_keep by recon), THEN farthest-point select
        # num_samples. quality_keep = 1.0 means pure novelty (no pre-filter).
        if quality_select and quality_keep < 1.0:
            n_keep = max(num_samples, int(round(quality_keep * len(candidates))))
            qsel = quality_topk_indices(candidates, X, n_keep, pca_dim=quality_pca_dim, seed=pool_seed)
            candidates = candidates[qsel]
            provenance = [provenance[i] for i in qsel]
        sel = farthest_point_select(candidates, X, num_samples, whiten_dim=novelty_whiten_dim, seed=pool_seed)
        candidates = candidates[sel]
        provenance = [provenance[i] for i in sel]
        sampler_info.update({"novelty_select": True, "novelty_pool_mult": novelty_pool_mult,
                             "novelty_pool_size": num_draw, "novelty_quality_keep": quality_keep if quality_select else 1.0,
                             "quality_pca_dim": quality_pca_dim,
                             "novelty_whiten_dim": min(novelty_whiten_dim, X.shape[0] - 1, X.shape[1])})
        if verbose:
            print(f"[Main] Novelty: pool {num_draw} -> quality-keep {quality_keep:.0%} -> "
                  f"farthest-point {num_samples}.")
    elif quality_select:
        sel = quality_filter_select(candidates, X, num_samples, keep_frac=quality_keep,
                                    pca_dim=quality_pca_dim, seed=pool_seed, score_method=quality_score_method)
        candidates = candidates[sel]
        provenance = [provenance[i] for i in sel]
        sampler_info.update({"quality_select": True, "quality_keep": quality_keep,
                             "quality_pool_mult": quality_pool_mult, "quality_pool_size": num_draw,
                             "quality_pca_dim": quality_pca_dim, "quality_score_method": quality_score_method})
        if verbose:
            print(f"[Main] Quality-gate ({quality_score_method}): pool {num_draw} -> keep top "
                  f"{quality_keep:.0%} -> {num_samples} at random.")
    return candidates, provenance, sampler_info


def nearest_original_styles(candidates, X, styles):
    """Each candidate's nearest original style (style label + L2 distance) in the flattened style
    space -- pure provenance, never shown to the model."""
    d2 = ((candidates ** 2).sum(axis=1)[:, None] + (X ** 2).sum(axis=1)[None, :]
          - 2.0 * candidates @ X.T)
    d2 = np.maximum(d2, 0.0)
    idx = d2.argmin(axis=1)
    return [{"style": styles[int(i)], "dist": round(float(np.sqrt(d2[r, i])), 3)}
            for r, i in enumerate(idx)]


def _origin_str(provenance, sample_index):
    """Human-readable origin of a sampled style (used as the sample's `generated_style`; the
    samples have NO style name)."""
    method = provenance["method"]
    if method == "extrap":
        return (f"{provenance['anchors'][0]} + {provenance['beta']:.2f}*"
                f"({provenance['anchors'][1]} - {provenance['anchors'][2]})")
    if method == "interp":
        return " + ".join(f"{w:.2f}*{a}" for a, w in zip(provenance["anchors"], provenance["weights"]))
    if method == "smote":
        return f"smote[{provenance['anchor']} -{provenance['u']:.2f}-> {provenance['neighbor']}]"
    if method == "smote_mixup":
        return (f"smote_mixup[{provenance['base']} +{provenance['u']:.2f}*"
                f"({provenance['delta_to']} - {provenance['delta_from']})]")
    return f"sample[{sample_index:03d}]"


def save_sampled_prompts(output_dir, candidates, begin, end, provenance, nearest, nvt, hidden,
                         sampler_info, source_folder, records, prompt_template):
    """
    Persist each sampled style as soft_prompts/sample_XXX.pt. Key "soft_prompt" is the ASSEMBLED
    cat([begin, style, end]) (so Qwen3Inference.generate(soft_prompt_embeds=...) round-trips it
    straight away); the bare "style" component and provenance are kept alongside. The fixed
    begin/end are identical across all samples. soft_prompts/index.json records the config.
    """
    import torch

    sp_dir = os.path.join(output_dir, SOFT_PROMPT_SUBDIR)
    os.makedirs(sp_dir, exist_ok=True)
    begin_t = begin.cpu().float()
    end_t = end.cpu().float()

    paths, entries = [], []
    for i in range(len(candidates)):
        style_t = torch.from_numpy(candidates[i].astype(np.float32).reshape(nvt, hidden))
        full = torch.cat([begin_t, style_t, end_t], dim=0)  # [num_begin + nvt + num_end, hidden]
        sp_path = os.path.join(sp_dir, f"sample_{i:03d}.pt")
        torch.save({
            "soft_prompt": full,                 # assembled, ready for engine.generate
            "style": style_t,                    # the SAMPLED style component only
            "num_begin_tokens": begin_t.shape[0],
            "num_style_tokens": nvt,
            "num_end_tokens": end_t.shape[0],
            "hidden_size": hidden,
            "sample_index": i,
            "sampler": sampler_info["sampler"],
            "provenance": provenance[i],
            "origin": _origin_str(provenance[i], i),
            "nearest_original": nearest[i],
            "prompt_template": prompt_template,
        }, sp_path)
        paths.append(sp_path)
        entries.append({
            "sample_index": i,
            "file": os.path.basename(sp_path),
            "origin": _origin_str(provenance[i], i),
            "provenance": provenance[i],
            "nearest_original": nearest[i],
        })

    index = {
        "config": {
            **sampler_info,
            "source_folder": source_folder,
            "num_source_styles": len(records),
            "num_begin_tokens": begin_t.shape[0],
            "num_style_tokens": nvt,
            "num_end_tokens": end_t.shape[0],
            "hidden_size": hidden,
            "frame_fixed": True,  # begin/end are NOT sampled; only the middle style is
            "prompt_template": prompt_template,
        },
        "source_styles": records,
        "samples": entries,
    }
    with open(os.path.join(sp_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    return paths


def save_task_pool(output_dir, task_id, candidates, begin, end, provenance, nearest, nvt, hidden,
                   sampler, prompt_template):
    """
    --per_task_pool: persist ONE task instance's own sampled pool as
    soft_prompts/task{task_id:04d}_s{si:02d}.pt. Each .pt carries the SAME keys as sample_XXX.pt
    (so downstream analysis loads them unchanged) plus "task_id"; the flat sample_XXX.pt files are
    NOT written in this mode. The shared index.json is written once by the caller after all task
    pools are drawn. Returns (paths, index entries) for this task.
    """
    import torch

    sp_dir = os.path.join(output_dir, SOFT_PROMPT_SUBDIR)
    os.makedirs(sp_dir, exist_ok=True)
    begin_t = begin.cpu().float()
    end_t = end.cpu().float()

    paths, entries = [], []
    for si in range(len(candidates)):
        style_t = torch.from_numpy(candidates[si].astype(np.float32).reshape(nvt, hidden))
        full = torch.cat([begin_t, style_t, end_t], dim=0)  # [num_begin + nvt + num_end, hidden]
        sp_path = os.path.join(sp_dir, f"task{task_id:04d}_s{si:02d}.pt")
        torch.save({
            "soft_prompt": full,                 # assembled, ready for engine.generate
            "style": style_t,                    # the SAMPLED style component only
            "num_begin_tokens": begin_t.shape[0],
            "num_style_tokens": nvt,
            "num_end_tokens": end_t.shape[0],
            "hidden_size": hidden,
            "sample_index": si,
            "task_id": task_id,
            "sampler": sampler,
            "provenance": provenance[si],
            "origin": _origin_str(provenance[si], si),
            "nearest_original": nearest[si],
            "prompt_template": prompt_template,
        }, sp_path)
        paths.append(sp_path)
        entries.append({
            "sample_index": si,
            "file": os.path.basename(sp_path),
            "origin": _origin_str(provenance[si], si),
            "provenance": provenance[si],
            "nearest_original": nearest[si],
        })
    return paths, entries


# ==================== Workers ====================


def _append_jsonl(path, record):
    """Append one record as a JSON line and flush, so it survives a process crash."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def _read_partial(partial_dir):
    """Read every _partial/worker_*.jsonl back into {(task_id, sample_index): sample} (later lines
    win; a torn final line from a crash is skipped). Single source of truth for resume AND the
    post-generation save."""
    done = {}
    for fp in sorted(glob.glob(os.path.join(partial_dir, "worker_*.jsonl"))):
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done[(rec["task_id"], rec["sample_index"])] = rec
    return done


def worker_fn(args):
    """
    Phase B worker: write the copy for each pre-assigned (request, sampled prompt) pair, then run
    the same downstream pipeline as promptplus.py. Tasks are
    (task_id, user_prompt, sample_idx, origin, soft_prompt_path) tuples.

    The sampled prompt's assembled cat([begin, style, end]) is loaded from its sample_XXX.pt and
    spliced in at the {soft_prompt} marker inside the combined USER prompt (instruction + marker +
    the request, no system prompt). The conditioning is NOT leaked into Step 2: the style is
    re-analyzed from the copy alone. Every finished sample is appended to `partial_path`.
    """
    (device, tasks, model_name, scoring_model_name, thinking_mode, prompt_template,
     style_template, valid_template, compliance_template, temperature, top_p, top_k,
     max_new_tokens, partial_path) = args

    # Ensure the repo root is importable in the subprocess (for `import models`).
    project_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from models.qwen3_engine import Qwen3Inference
    from models.gemini_engine import GeminiInference

    print(f"[Worker {device}] Loading model on {device} for {len(tasks)} tasks...")
    engine = Qwen3Inference(model_name=model_name, device=device)
    score_engine = GeminiInference(model_name=scoring_model_name)
    print(f"[Worker {device}] Model loaded. Starting inference...")

    def _parse_binary(raw):
        for ch in raw:
            if ch in "01":
                return int(ch)
        return -1

    worker_results = []
    for count, (task_id, user_prompt, sample_idx, origin, soft_prompt_path) in enumerate(tasks, 1):
        print(f"[Worker {device}] [{count}/{len(tasks)}] Task {task_id}, Sample {sample_idx} "
              f"<= {os.path.basename(soft_prompt_path)} ({origin[:50]})")

        # Step 1: write the copy conditioned on the SAMPLED style soft prompt. The assembled
        # cat([begin, style, end]) is spliced at the marker inside the combined user prompt; the
        # request is filled into the {user_prompt} slot via str.replace (the marker's own braces
        # would trip str.format).
        soft_prompt_embeds = Qwen3Inference.load_soft_prompt(soft_prompt_path)["soft_prompt"]
        gen_prompt = prompt_template.replace("{user_prompt}", user_prompt)
        gen_result = engine.generate(prompt=gen_prompt,
                                     thinking_mode=thinking_mode, do_sample=True,
                                     temperature=temperature, top_p=top_p, top_k=top_k,
                                     max_new_tokens=max_new_tokens, soft_prompt_embeds=soft_prompt_embeds)
        content = gen_result["content"]
        print(f"[Worker {device}]   Content: {content[:60]}{'...' if len(content) > 60 else ''}")

        # Step 2: extract the style from the copy alone (no system prompt, no soft prompt -- a meta
        # summarization task).
        style_prompt = style_template.format(content=content)
        style_result = engine.generate(prompt=style_prompt, thinking_mode=False, do_sample=False)
        style = style_result["content"].strip().strip(_STRIP_CHARS)

        # Step 3: quality evaluation -- two independent dimensions via the Gemini API.
        valid_prompt = valid_template.format(content=content)
        valid_result = score_engine.generate(prompt=valid_prompt)
        if valid_result.get("error"):
            print(f"[Worker {device}]   Valid scoring failed: {valid_result['error']}")
            valid_score = -1
        else:
            valid_score = _parse_binary(valid_result["content"].strip())

        if valid_score <= 0:
            compliance_score = -1
        else:
            # Compliance judged against the raw request (the sampled prompt has no text form).
            compliance_prompt = compliance_template.format(user_prompt=user_prompt, content=content)
            compliance_result = score_engine.generate(prompt=compliance_prompt)
            if compliance_result.get("error"):
                print(f"[Worker {device}]   Compliance scoring failed: {compliance_result['error']}")
                compliance_score = -1
            else:
                compliance_score = _parse_binary(compliance_result["content"].strip())

        final_score = 0 if valid_score == 0 else (-1 if compliance_score < 0 else valid_score * compliance_score)
        print(f"[Worker {device}]   Valid: {valid_score}, Compliance: {compliance_score}, Final: {final_score}")

        sample = {
            "task_id": task_id,
            "sample_index": sample_idx,
            "full_prompt": gen_prompt,
            "prompt": user_prompt,
            "generated_style": origin,  # provenance string of the sampled style, no real name
            "soft_prompt_path": os.path.basename(soft_prompt_path),
            "content": content,
            "thinking_content": gen_result["thinking_content"],
            "style": style,
            "valid_score": valid_score,
            "compliance_score": compliance_score,
            "final_score": final_score,
        }
        worker_results.append(sample)
        _append_jsonl(partial_path, sample)

    print(f"[Worker {device}] Done. Processed {len(worker_results)} samples.")
    return worker_results


def recompute_worker_fn(args):
    """Recompute quality scores only (reuses existing content). Tasks are
    (task_id, sample_idx, user_prompt, content) tuples."""
    device, tasks, scoring_model_name, valid_template, compliance_template = args

    # Ensure the repo root is importable in the subprocess (for `import models`).
    project_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from models.gemini_engine import GeminiInference

    print(f"[Recompute Worker {device}] Initializing scoring client for {len(tasks)} tasks...")
    score_engine = GeminiInference(model_name=scoring_model_name)

    def _parse_binary(raw):
        for ch in raw:
            if ch in "01":
                return int(ch)
        return -1

    worker_results = []
    for count, (task_id, sample_idx, user_prompt, content) in enumerate(tasks, 1):
        valid_prompt = valid_template.format(content=content)
        valid_result = score_engine.generate(prompt=valid_prompt)
        if valid_result.get("error"):
            valid_score = -1
        else:
            valid_score = _parse_binary(valid_result["content"].strip())

        if valid_score <= 0:
            compliance_score = -1
        else:
            compliance_prompt = compliance_template.format(user_prompt=user_prompt, content=content)
            compliance_result = score_engine.generate(prompt=compliance_prompt)
            if compliance_result.get("error"):
                compliance_score = -1
            else:
                compliance_score = _parse_binary(compliance_result["content"].strip())

        final_score = 0 if valid_score == 0 else (-1 if compliance_score < 0 else valid_score * compliance_score)
        worker_results.append({
            "task_id": task_id, "sample_index": sample_idx,
            "valid_score": valid_score, "compliance_score": compliance_score, "final_score": final_score,
        })

    print(f"[Recompute Worker {device}] Done. Processed {len(worker_results)} samples.")
    return worker_results


# ==================== Main Logic ====================


def load_prompts(csv_path):
    """Load advertising requests from a CSV file (column "user_prompt")."""
    prompts = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            prompt = row["user_prompt"].strip()
            if prompt:
                prompts.append(prompt)
    return prompts


def run_final_evaluation(output_dir, embed_device=EMBED_DEVICE):
    """Phase C: compute the dashboard metrics with utils/util_eval.evaluate_all (per-task
    similarity matrices disk-cached for analysis/report.py; metrics also written to
    evaluation.json). Matches promptplus.py's run_final_evaluation."""
    from utils import util_eval

    util_eval.EMBED_DEVICE = embed_device
    print("\n" + "=" * 60)
    print("Final Evaluation (utils/util_eval.py)")
    print("=" * 60)
    metrics = util_eval.evaluate_all(output_dir)
    for name, value in metrics.items():
        print(f"  {name}: {value}")
    eval_path = os.path.join(output_dir, "evaluation.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"  Metrics saved to: {eval_path}")
    print("=" * 60)
    return metrics


def _param_tag(temperature, top_p, top_k):
    """t<temp>p<topp>k<topk> tag: (1.0, 0.95, 100) -> 't1p095k100'."""
    def fmt(x):
        return ("%g" % x).replace(".", "")
    return f"t{fmt(temperature)}p{fmt(top_p)}k{fmt(top_k)}"


def default_output_folder(sampler, temperature, top_p, top_k, novelty_select=True):
    return OUTPUT_FOLDER_TEMPLATE.format(sampler=sampler + ("ns" if novelty_select else ""),
                                         tag=_param_tag(temperature, top_p, top_k))


def run_exploration(device_ids, sampler, num_samples, scale, seed, k, max_anchor_weight,
                    norm_match, source_folder, temperature=1.0, top_p=0.95, top_k=100,
                    output_folder=None, skip_eval=False, novelty_select=True,
                    novelty_pool_mult=NOVELTY_POOL_MULT, novelty_whiten_dim=NOVELTY_WHITEN_DIM,
                    num_prompts=None, split="test", val_repeat=DEFAULT_VAL_REPEAT,
                    embed_device=EMBED_DEVICE,
                    quality_select=True, quality_keep=0.9, quality_pool_mult=2,
                    quality_pca_dim=exploration.PCA_DIM, quality_score_method="recon", mixed_mode=MIXED_MODE,
                    interp_ratio=INTERP_RATIO, per_task_pool=False):
    """Sample new ad-style STYLE soft prompts (begin/end fixed) from explore_training's
    distillates, then run N samples per request (one per sampled prompt) across GPUs."""
    run_settings = dict(locals(), uniform_base=UNIFORM_BASE, model=MODEL_NAME, judge=SCORING_MODEL_NAME)
    if scale is None:
        scale = SAMPLER_DEFAULTS[sampler]["scale"]
    if k is None:
        k = {"smote": SMOTE_NEIGHBORS, "mixed_smote": MIXED_SMOTE_NEIGHBORS}.get(sampler, K_ANCHORS)

    if output_folder is None:
        output_folder = f"paper_{split}_" + default_output_folder(sampler, temperature, top_p, top_k, novelty_select)
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    exploration.record_run_settings(output_dir, run_settings)
    # The source distillates live under explore_training's HISTORY_DIR (_history_poster), not under
    # this script's _test output dir, so resolve them from TRAIN_DIR.
    source_dir = os.path.join(TRAIN_DIR, source_folder)

    devices = [f"cuda:{d}" for d in device_ids]
    num_workers = len(devices)

    # Load requests; deterministic val/test split (shuffle with SPLIT_SEED) -- matches
    # promptplus.py so the sampling experiment and the ad-copy baseline share the same splits.
    prompts = load_prompts(PROMPT_CSV)
    prompt_items = list(enumerate(prompts))  # (task_id, user_prompt); task_id drives task_XXX.json
    if split in ("val", "test"):
        shuffled = list(prompt_items)
        random.Random(SPLIT_SEED).shuffle(shuffled)
        n_val = round(0.1 * len(shuffled))
        prompt_items = shuffled[:n_val] if split == "val" else shuffled[n_val:]
    elif split != "all":
        raise ValueError(f"Unknown --split {split!r} (expected 'all', 'val', or 'test')")
    if num_prompts is not None:
        prompt_items = prompt_items[:num_prompts]

    # The val set is small. When --split val, replicate each selected val task `val_repeat` times
    # so the val metric averages over more INDEPENDENT draws of the SAME task. Each replica gets a
    # unique effective task_id (orig + r*len(prompts); the stride exceeds every original id, so the
    # per-replica id ranges never overlap), which gives it its own task_XXX.json. Replicas of a val
    # task share the one global sampled-soft-prompt pool (Phase A draws a single pool for the whole
    # run), but each copy is an independent high-temperature generation, so the per-replica results
    # differ. (With --per_task_pool each replica instead gets its OWN pool, keyed on its effective
    # task_id -- replicas then differ in both the pool AND the generation draw.) Replica 0 keeps the
    # original task_id, so a 1x val run is unchanged. Only val is replicated; 'all'/'test' ignore
    # val_repeat.
    num_selected = len(prompt_items)  # distinct tasks chosen by the split (pre-replication)
    if split == "val" and val_repeat > 1:
        stride = len(prompts)
        prompt_items = [
            (task_id + r * stride, question)
            for r in range(val_repeat)
            for task_id, question in prompt_items
        ]

    num_prompts = len(prompt_items)

    print("=" * 60)
    print("Explore-Sampling (ad-style sampled; begin/end fixed) - Multi-GPU")
    print("=" * 60)
    print(f"  Model: {MODEL_NAME}")
    print(f"  Devices: {devices}  Workers: {num_workers}")
    print(f"  Prompts: {num_selected}  Split: {split}")
    if split == "val" and val_repeat > 1:
        print(f"  Val replication: x{val_repeat}  ({num_selected} val tasks -> {num_prompts} task instances)")
    print(f"  Samples per request (= sampled styles): {num_samples}")
    print(f"  Soft prompt source: {source_dir} (read-only)")
    print(f"  Sampler: {sampler}  scale: {scale}  seed: {seed}  norm_match: {norm_match}")
    if per_task_pool:
        print(f"  Per-task pools: ON (independent pool per task instance; "
              f"pool_seed = seed*1000003 + task_id)")
    if quality_select:
        print(f"  Quality gate: {quality_score_method}, keep {quality_keep:.0%} of {quality_pool_mult}x pool")
    if novelty_select:
        print(f"  Novelty selection: farthest-point over a {novelty_pool_mult}x pool")
    print(f"  Temperature: {temperature}  Top-p: {top_p}  Top-k: {top_k}")
    print(f"  Output dir: {output_dir}")
    print("=" * 60)

    # ==================== Phase A: sample the style pool(s) (CPU) ====================
    if per_task_pool:
        print(f"\n[Main] Phase A: sampling a PER-TASK pool of {num_samples} STYLE soft prompts "
              f"for each of {num_prompts} task instances from {source_folder} "
              f"(begin/end held fixed) ...")
    else:
        print(f"\n[Main] Phase A: sampling {num_samples} new STYLE soft prompts from {source_folder} "
              f"(begin/end held fixed) ...")
    records, X, begin, end, nvt, hidden, prompt_template = load_source_styles(source_dir)
    style_labels = [r["label"] for r in records]
    print(f"[Main] Loaded {len(records)} source styles [{nvt}, {hidden}]; fixed frame "
          f"begin {tuple(begin.shape)} / end {tuple(end.shape)}.")

    if per_task_pool:
        # --per_task_pool: an INDEPENDENT pool per (effective) task instance -- every entry of
        # prompt_items AFTER val_repeat replication, so each val replica draws its own pool too.
        # Each pool runs the SAME sampling stack as the global path (_draw_pool), but keyed on a
        # deterministic per-task seed: pool_seed = seed*1000003 + task_id (norm-match uses
        # pool_seed + 1 inside sample_candidates; PCA/FPS random_state = pool_seed, exactly as the
        # global path passes `seed`). A run then averages ~num_prompts independent draws instead
        # of riding one shared "anchor-basin lottery" pool.
        style_pools = {}
        task_entries = []
        sampler_info = None
        for ti, (task_id, _) in enumerate(prompt_items, 1):
            pool_seed = seed * 1000003 + task_id
            candidates, provenance, pool_info = _draw_pool(
                X, style_labels, sampler, num_samples, scale, pool_seed, k, max_anchor_weight,
                norm_match, mixed_mode, interp_ratio, novelty_select, novelty_pool_mult,
                novelty_whiten_dim, quality_select, quality_keep, quality_pool_mult,
                quality_pca_dim, quality_score_method, verbose=False)
            nearest = nearest_original_styles(candidates, X, style_labels)
            sp_paths, entries = save_task_pool(output_dir, task_id, candidates, begin, end,
                                               provenance, nearest, nvt, hidden,
                                               pool_info["sampler"], prompt_template)
            origins = [_origin_str(provenance[i], i) for i in range(len(candidates))]
            style_pools[task_id] = list(zip(origins, sp_paths))
            task_entries.append({"task_id": task_id, "pool_seed": pool_seed, "samples": entries})
            if sampler_info is None:
                # Run-level config echo: the per-pool sampler_info minus its pool seed (identical
                # across tasks apart from the seed), plus the per-task-pool provenance.
                sampler_info = {**pool_info, "seed": seed, "per_task_pool": True,
                                "per_task_seed": "seed*1000003 + task_id"}
            if ti == 1 or ti % 50 == 0 or ti == num_prompts:
                print(f"[Main]   pool {ti}/{num_prompts}: task {task_id:04d} "
                      f"(pool_seed {pool_seed})")
        if sampler_info is None:  # no prompts selected; keep the config echo well-formed
            sampler_info = {"sampler": sampler, "scale": scale, "seed": seed,
                            "norm_match": norm_match, "per_task_pool": True,
                            "per_task_seed": "seed*1000003 + task_id"}
        # ONE index.json for the whole run: run config + per-task provenance lists. No flat
        # sample_XXX.pt files are written in this mode.
        index = {
            "config": {
                **sampler_info,
                "source_folder": source_folder,
                "num_source_styles": len(records),
                "num_begin_tokens": begin.shape[0],
                "num_style_tokens": nvt,
                "num_end_tokens": end.shape[0],
                "hidden_size": hidden,
                "frame_fixed": True,  # begin/end are NOT sampled; only the middle style is
                "prompt_template": prompt_template,
            },
            "source_styles": records,
            "tasks": task_entries,
        }
        sp_dir = os.path.join(output_dir, SOFT_PROMPT_SUBDIR)
        os.makedirs(sp_dir, exist_ok=True)
        with open(os.path.join(sp_dir, "index.json"), "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False, indent=2)
        print(f"[Main] Sampled {num_prompts} per-task pools x {num_samples} styles -> {sp_dir}/ "
              f"(one shared index.json).")
    else:
        candidates, provenance, sampler_info = _draw_pool(
            X, style_labels, sampler, num_samples, scale, seed, k, max_anchor_weight,
            norm_match, mixed_mode, interp_ratio, novelty_select, novelty_pool_mult,
            novelty_whiten_dim, quality_select, quality_keep, quality_pool_mult,
            quality_pca_dim, quality_score_method)
        nearest = nearest_original_styles(candidates, X, style_labels)
        sp_paths = save_sampled_prompts(output_dir, candidates, begin, end, provenance, nearest,
                                        nvt, hidden, sampler_info, source_folder, records,
                                        prompt_template)
        origins = [_origin_str(provenance[i], i) for i in range(num_samples)]
        print(f"[Main] Sampled {num_samples} styles -> {os.path.join(output_dir, SOFT_PROMPT_SUBDIR)}/")

        # Every request shares the same global pool of (origin, soft_prompt_path).
        global_pool = list(zip(origins, sp_paths))
        style_pools = {task_id: global_pool for task_id, _ in prompt_items}

    # ==================== Phase B: write a copy for every (request, sampled prompt) pair ====================
    all_tasks = []
    for task_id, user_prompt in prompt_items:
        for sample_idx, (origin, sp_path) in enumerate(style_pools.get(task_id, []), 1):
            all_tasks.append((task_id, user_prompt, sample_idx, origin, sp_path))
    total_tasks = len(all_tasks)

    partial_dir = os.path.join(output_dir, "_partial")
    os.makedirs(partial_dir, exist_ok=True)
    done = _read_partial(partial_dir)
    pending = [t for t in all_tasks if (t[0], t[2]) not in done]
    if done:
        print(f"\n[Main] Resume: {len(done)}/{total_tasks} samples already in {partial_dir}/ ; "
              f"{len(pending)} pending.")
    print(f"\n[Main] Phase B: writing copy for {len(pending)} of {total_tasks} "
          f"(request, sampled-prompt) pairs...")

    if pending:
        chunks = [[] for _ in range(num_workers)]
        for i, task in enumerate(pending):
            chunks[i % num_workers].append(task)
        worker_args = [
            (devices[i], chunks[i], MODEL_NAME, SCORING_MODEL_NAME, THINKING_MODE,
             prompt_template, STYLE_EXTRACTION_TEMPLATE, VALID_EVAL_TEMPLATE,
             COMPLIANCE_EVAL_TEMPLATE, temperature, top_p, top_k, MAX_NEW_TOKENS,
             os.path.join(partial_dir, f"worker_{i}.jsonl"))
            for i in range(num_workers)
        ]
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as executor:
            futures = {executor.submit(worker_fn, arg): arg[0] for arg in worker_args}
            for future in as_completed(futures):
                device_name = futures[future]
                try:
                    worker_results = future.result()
                    print(f"\n[Main] Worker {device_name} returned {len(worker_results)} results.")
                except Exception as e:
                    print(f"\n[Main] Worker {device_name} failed with error: {e}")
                    import traceback
                    raise
    else:
        print("[Main] All samples already generated; skipping generation.")

    # ==================== Group & Save Results ====================
    all_results = list(_read_partial(partial_dir).values())
    task_results = {}
    for result in all_results:
        task_results.setdefault(result["task_id"], []).append(result)

    for task_id, user_prompt in prompt_items:
        samples = task_results.get(task_id, [])
        samples.sort(key=lambda x: x["sample_index"])
        if len(samples) != num_samples:
            raise RuntimeError(f"Task {task_id} produced {len(samples)}/{num_samples} samples.")

        pregenerated_pairs = style_pools.get(task_id, [])
        pregenerated_origins = [origin for origin, _ in pregenerated_pairs]
        pregenerated_soft_prompts = [os.path.basename(p) for _, p in pregenerated_pairs]

        # Raw extracted-style statistics (no merging -- util_eval clusters for the metrics).
        styles = [s["style"] for s in samples]
        unique_styles = list(set(styles))
        style_counts = {}
        for s in styles:
            style_counts[s] = style_counts.get(s, 0) + 1
        style_counts_sorted = dict(sorted(style_counts.items(), key=lambda x: x[1], reverse=True))

        valid_scores = [s["valid_score"] for s in samples]
        compliance_scores = [s["compliance_score"] for s in samples]
        final_scores = [s["final_score"] for s in samples]
        valid_distribution = {"0": valid_scores.count(0), "1": valid_scores.count(1), "invalid": valid_scores.count(-1)}
        compliance_distribution = {"0": compliance_scores.count(0), "1": compliance_scores.count(1), "invalid": compliance_scores.count(-1)}
        final_distribution = {"0": final_scores.count(0), "1": final_scores.count(1), "invalid": final_scores.count(-1)}

        output_data = {
            "config": {
                "model": MODEL_NAME,
                "devices": devices,
                "num_workers": num_workers,
                "prompt_template": prompt_template,
                "conditioning": "sampled_style_soft_prompt",
                "source_folder": source_folder,
                "num_source_styles": len(records),
                "sampler": sampler,
                "sampler_config": sampler_info,
                "user_prompt": user_prompt,
                "num_samples": num_samples,
                "thinking_mode": THINKING_MODE,
                "split": split,
            },
            "statistics": {
                "total_samples": len(samples),
                "pregenerated_styles_count": len(pregenerated_origins),
                "pregenerated_styles": pregenerated_origins,
                "pregenerated_soft_prompts": pregenerated_soft_prompts,
                "unique_styles_count": len(unique_styles),
                "unique_styles": unique_styles,
                "style_distribution": style_counts_sorted,
                "valid_distribution": valid_distribution,
                "compliance_distribution": compliance_distribution,
                "final_distribution": final_distribution,
            },
            "samples": samples,
        }
        with open(os.path.join(output_dir, f"task_{task_id:03d}.json"), "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("Explore-Sampling Complete!")
    print("=" * 60)
    print(f"Sampler: {sampler} ({sampler_info})")
    print(f"Total requests: {num_prompts}  Samples per request: {num_samples}")
    print(f"Total samples collected: {len(all_results)}")
    print(f"Results saved to: {output_dir}")
    print("\nPer-task style counts (sampled / raw extracted):")
    print("-" * 40)
    for task_id, user_prompt in prompt_items:
        samples = task_results.get(task_id, [])
        pre_count = len(style_pools.get(task_id, []))
        raw_count = len(set(s["style"] for s in samples))
        f_scores = [s["final_score"] for s in samples]
        print(f"  Task {task_id:03d} ({len(samples)} samples, {pre_count} sampled / {raw_count} raw styles, "
              f"F1={f_scores.count(1)}): {user_prompt[:36]}...")
    print("=" * 60)

    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=embed_device)


def run_recompute(device_ids, output_folder, skip_eval=False, embed_device=EMBED_DEVICE):
    """Recompute quality scores from existing task_XXX.json (reuses content/styles), overwrite them
    in place, then re-evaluate."""
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    if not os.path.isdir(output_dir):
        raise FileNotFoundError(f"Output dir does not exist: {output_dir}")

    devices = [f"cuda:{d}" for d in device_ids]
    num_workers = len(devices)

    task_files = sorted(glob.glob(os.path.join(output_dir, "task_*.json")))
    if not task_files:
        raise FileNotFoundError(f"No task_*.json found in {output_dir}")

    file_data_map = {}
    all_tasks = []
    for fp in task_files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        base = os.path.basename(fp)
        try:
            task_id = int(base.replace("task_", "").replace(".json", ""))
        except ValueError:
            continue
        file_data_map[task_id] = (fp, data)
        # Compliance is judged against the raw request (config.user_prompt), not sample["prompt"].
        user_prompt = data.get("config", {}).get("user_prompt", "")
        for sample in data.get("samples", []):
            all_tasks.append((task_id, sample.get("sample_index"), user_prompt, sample.get("content", "")))

    print("=" * 60)
    print("Explore-Sampling - Recompute Quality Scores")
    print("=" * 60)
    print(f"  Devices: {devices}  Task files: {len(file_data_map)}  Samples: {len(all_tasks)}")
    print("=" * 60)

    chunks = [[] for _ in range(num_workers)]
    for i, t in enumerate(all_tasks):
        chunks[i % num_workers].append(t)
    worker_args = [(devices[i], chunks[i], SCORING_MODEL_NAME, VALID_EVAL_TEMPLATE, COMPLIANCE_EVAL_TEMPLATE)
                   for i in range(num_workers)]

    all_results = []
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as executor:
        futures = {executor.submit(recompute_worker_fn, arg): arg[0] for arg in worker_args}
        for future in as_completed(futures):
            device_name = futures[future]
            try:
                all_results.extend(future.result())
            except Exception as e:
                print(f"\n[Main] Recompute worker {device_name} failed: {e}")
                import traceback
                traceback.print_exc()

    score_lookup = {(r["task_id"], r["sample_index"]): r for r in all_results}
    for task_id, (fp, data) in file_data_map.items():
        samples = data.get("samples", [])
        for sample in samples:
            new_scores = score_lookup.get((task_id, sample.get("sample_index")))
            if new_scores is None:
                continue
            sample["valid_score"] = new_scores["valid_score"]
            sample["compliance_score"] = new_scores["compliance_score"]
            sample["final_score"] = new_scores["final_score"]
        valid_scores = [s.get("valid_score", -1) for s in samples]
        compliance_scores = [s.get("compliance_score", -1) for s in samples]
        final_scores = [s.get("final_score", -1) for s in samples]
        stats = data.setdefault("statistics", {})
        stats["valid_distribution"] = {"0": valid_scores.count(0), "1": valid_scores.count(1), "invalid": valid_scores.count(-1)}
        stats["compliance_distribution"] = {"0": compliance_scores.count(0), "1": compliance_scores.count(1), "invalid": compliance_scores.count(-1)}
        stats["final_distribution"] = {"0": final_scores.count(0), "1": final_scores.count(1), "invalid": final_scores.count(-1)}
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"\n[Main] Recompute complete: {len(file_data_map)} files, {len(all_results)} samples re-scored.")
    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=embed_device)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Explore-Sampling: sample new ad-style STYLE soft prompts (begin/end fixed) "
                    "from explore_training's distillates and run the ad-copy experiment - Multi-GPU")
    parser.add_argument("--devices", type=int, nargs="+", default=DEFAULT_DEVICES,
                        help="CUDA IDs for generation workers (default: 0).")
    parser.add_argument("--sampler", type=str, choices=list(SAMPLER_DEFAULTS.keys()), default=SAMPLER,
                        help=f"Style sampling strategy (default: {SAMPLER}). mixed/smote/mixed_smote.")
    parser.add_argument("--num_samples", type=int, default=NUM_SAMPLES,
                        help=f"Number of outputs per task (default: {NUM_SAMPLES}).")
    parser.add_argument("--num_prompts", type=int, default=None,
                        help="Use only the first N requests (default: all)")
    parser.add_argument("--source_folder", type=str, default=SOURCE_FOLDER,
                        help=f"Training directory under {TRAIN_DIR} (default: {SOURCE_FOLDER}).")
    parser.add_argument("--scale", type=float, default=None,
                        help="Upper bound s for the exploration step (paper sampler: 1.0).")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Random seed (default: {SEED})")
    parser.add_argument("--k", type=int, default=None,
                        help=f"mixed anchors (default {K_ANCHORS}); smote/mixed_smote neighbors "
                             f"(default {SMOTE_NEIGHBORS}/{MIXED_SMOTE_NEIGHBORS})")
    parser.add_argument("--max_anchor_weight", type=float, default=MAX_ANCHOR_WEIGHT,
                        help=f"mixed: cap on any Dirichlet anchor weight (default: {MAX_ANCHOR_WEIGHT})")
    parser.add_argument("--mixed_mode", type=str, choices=["interp", "extrap", "both"], default=MIXED_MODE,
                        help=f"mixed/mixed_smote variant: 'interp' (Dirichlet/local interp only), 'extrap' "
                             f"(delta extrapolation only), or 'both' (per-sample mix, see --interp_ratio) "
                             f"(default: {MIXED_MODE})")
    parser.add_argument("--interp_ratio", type=float, default=INTERP_RATIO,
                        help=f"mixed/mixed_smote with --mixed_mode both: P(interp) per sample, so "
                             f"1-this = P(extrap) (default: {INTERP_RATIO}; ignored for pure interp/extrap)")
    parser.add_argument("--no_norm_match", action="store_true",
                        help="Disable rescaling sampled styles to the originals' deviation norms")
    parser.add_argument("--uniform_base", action="store_true",
                        help="Mechanism ablation: draw synthesis bases uniformly instead of the "
                             "density-aware (ADASYN kNN-distance) weighting.")
    parser.add_argument("--novelty_select", action=argparse.BooleanOptionalAction, default=True,
                        help="Run farthest-point selection on surviving candidates (default: on).")
    parser.add_argument("--novelty_pool_mult", type=int, default=NOVELTY_POOL_MULT,
                        help=f"--novelty_select: pool size = this x num_samples (default: {NOVELTY_POOL_MULT})")
    parser.add_argument("--novelty_whiten_dim", type=int, default=NOVELTY_WHITEN_DIM,
                        help="FPS space: 0 uses calibrated vectors (default); a positive value enables whitened PCA.")
    parser.add_argument("--per_task_pool", action="store_true",
                        help="Draw an INDEPENDENT sampled-style pool per task instance (pool_seed = "
                             "seed*1000003 + task_id; val replicas count as separate instances) "
                             "instead of ONE shared global pool, so run-level diversity averages "
                             "many draws instead of one anchor-basin lottery. Saves "
                             "soft_prompts/taskNNNN_sSS.pt + a single index.json (no sample_XXX.pt). "
                             "Default: off (single global pool, behaviour unchanged).")
    parser.add_argument("--no_quality_select", action="store_true",
                        help="Skip the PCA reconstruction filter. Farthest-point selection has its own switch.")
    parser.add_argument("--quality_keep", type=float, default=NOVELTY_QUALITY_KEEP,
                        help=f"quality gate: fraction of the pool passing the recon gate "
                             f"(default: {NOVELTY_QUALITY_KEEP}; 1.0 = pure novelty, no recon pre-filter)")
    parser.add_argument("--quality_pool_mult", type=int, default=2,
                        help="Pool multiplier for the quality-only ablation (default: 2); the full method uses --novelty_pool_mult.")
    parser.add_argument("--quality_pca_dim", type=int, default=exploration.PCA_DIM,
                        help="quality gate: PCA dim of the reconstruction subspace (appendix default: 32)")
    parser.add_argument("--quality_score_method", type=str, choices=["recon", "mean"], default="recon",
                        help="Quality-only ablation score; the full method uses PCA reconstruction error.")
    parser.add_argument("--embed_device", type=str, default=EMBED_DEVICE,
                        help=f"CUDA device for the final-eval embedding model (default: {EMBED_DEVICE})")
    parser.add_argument("--temperature", type=float, default=None,
                        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE})")
    parser.add_argument("--top_p", type=float, default=DEFAULT_TOP_P, help="Top-p (default: 0.95)")
    parser.add_argument("--top_k", type=int, default=DEFAULT_TOP_K, help="Top-k (default: 100)")
    parser.add_argument("--output_folder", type=str, default=None,
                        help=f"Destination under {HISTORY_DIR}. The default folder includes the split and decoder settings.")
    parser.add_argument("--recompute_score", action="store_true",
                        help="Skip generation; only recompute quality scores from existing files, then re-evaluate")
    parser.add_argument("--skip_eval", action="store_true", help="Skip the final embedding metrics. Generation still requests Gemini validity and compliance scores.")
    parser.add_argument("--split", type=str, choices=["all", "val", "test"], default="test",
                        help="Benchmark split (default: test). Seed 42 assigns 10%% to validation and 90%% to test.")
    parser.add_argument("--val_repeat", type=int, default=DEFAULT_VAL_REPEAT,
                        help=f"Repeat each validation task this many times (default: {DEFAULT_VAL_REPEAT}). Applies only to val.")
    parser.epilog = "Validity and compliance use the Gemini-3.5-Flash API. Final metrics use Qwen3-Embedding-4B."
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    UNIFORM_BASE = args.uniform_base
    if args.temperature is None:
        args.temperature = DEFAULT_TEMPERATURE
    output_folder = args.output_folder or f"paper_{args.split}_" + default_output_folder(
        args.sampler, args.temperature, args.top_p, args.top_k, novelty_select=args.novelty_select)
    if args.recompute_score:
        run_recompute(device_ids=args.devices, output_folder=output_folder,
                      skip_eval=args.skip_eval, embed_device=args.embed_device)
    else:
        run_exploration(
            device_ids=args.devices, sampler=args.sampler, num_samples=args.num_samples,
            scale=args.scale, seed=args.seed, k=args.k, max_anchor_weight=args.max_anchor_weight,
            norm_match=not args.no_norm_match, source_folder=args.source_folder,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
            output_folder=output_folder, skip_eval=args.skip_eval, novelty_select=args.novelty_select,
            novelty_pool_mult=args.novelty_pool_mult, novelty_whiten_dim=args.novelty_whiten_dim,
            num_prompts=args.num_prompts, split=args.split, val_repeat=args.val_repeat,
            embed_device=args.embed_device,
            quality_select=not args.no_quality_select, quality_keep=args.quality_keep,
            quality_pool_mult=args.quality_pool_mult, quality_pca_dim=args.quality_pca_dim,
            quality_score_method=args.quality_score_method, mixed_mode=args.mixed_mode,
            interp_ratio=args.interp_ratio, per_task_pool=args.per_task_pool,
        )
