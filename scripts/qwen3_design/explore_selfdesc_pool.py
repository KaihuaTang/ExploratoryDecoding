"""
explore_selfdesc_pool.py -- build the explored-style SURROGATE pool for ProDesign ExpEnhance:
sampled soft prompts -> zero-shot design-style self-descriptions.

PORT of scripts/qwen3_poster/explore_selfdesc_pool.py. Only the four config constants below
(TRAIN_DIR, SOURCE_FOLDER, HISTORY_DIR, PROBE_QUESTION) and this docstring differ; every phase
reuses the sibling scripts/qwen3_design/explore_sampling.py machinery, whose API is identical to
the poster copy. Added 2026-07-30 so the appendix surrogate figure can show a ProDesign column --
the reported ProDesign ExpEnhance cells of Table 1 use the seed-only pool (softprompt_pool_size=0),
so this pool is illustrative, not a table input.

The design pselect pipeline conditions a cloud model on TEXT style descriptions, so the
qwen3_design soft-prompt exploration cannot feed it directly. This pool builder bridges the two
in ONE process on a single GPU:

  Phase A  (CPU)   : sample --pool_size diverse ad-style STYLE soft prompts from
                     explore_training's distillates (begin/end frame fixed), reusing the sibling
                     explore_sampling.py machinery verbatim -- mixed_smote/extrap sampling,
                     norm-match, recon quality pre-filter (off by default: quality_keep 1.0) and
                     farthest-point novelty selection over a --novelty_pool_mult oversampled
                     pool. Each assembled cat([begin, style, end]) is saved to
                     <output_dir>/soft_prompts/sample_XXX.pt (+ index.json config echo) with the
                     exact keys explore_sampling.save_sampled_prompts writes.
  Phase SD (Qwen3) : for each sampled soft prompt, GREEDY-decode (do_sample=False) a short style
                     self-description and save the pool to
                     <output_dir>/soft_prompts/self_descriptions.json
                     = [{pool_index, soft_prompt, origin, self_description}, ...], the schema
                     gemini_poster/explore_sampling_pselect.load_softprompt_pool() reads (it
                     takes the "self_description" field of each record).

*** ZERO-SHOT PROBE (deviation from the persona pipeline) ***
The persona pipeline (gemini_persona/explore_sampling_selfdesc.py) decodes a self-introduction
that the soft prompts were TRAINED to answer (SELF_DESCRIPTION_QUESTION is a training anchor).
Design style training has NO self-description anchor, so the decode here is a ZERO-SHOT probe:
the probe prompt is built with the SAME template mechanics the parent uses at inference -- the
trained combined user-prompt template with the soft-prompt marker present (so the
soft_prompt_embeds splice works), its {user_prompt} request slot filled via str.replace -- but
the design request is replaced by a probe question asking the model to DESCRIBE its style instead
of writing a proposal. The description quality is therefore not guaranteed by training; it is whatever
the soft prompt induces the base model to say about itself.

This is a POOL BUILDER, not an experiment run: no prompt split, no generation over requests, no
evaluation. Point the design pselect at <output_dir>/soft_prompts/self_descriptions.json.

Usage:
    conda activate vlm
    python scripts/qwen3_design/explore_selfdesc_pool.py --device 1 \
        --output_dir /abs/path/to/selfdesc_pool_ne50_p100
    # or a name relative to _history_qwen3_design/_test/
    python scripts/qwen3_design/explore_selfdesc_pool.py --output_dir selfdesc_pool_K1nvt4
"""

import os
import sys
import json
import argparse

# This file lives at scripts/qwen3_poster/, two levels below the repo root. Put the repo root on
# sys.path so `import models` resolves; the script's own dir is forced FIRST so the sibling
# imports below (explore_sampling -> explore_training) resolve to the qwen3_poster copies, not a
# same-named module at the repo root (same remove-then-insert guard as explore_sampling.py).
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (_PROJECT_ROOT, _SCRIPT_DIR):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

# Shared Phase A machinery (READ-ONLY reuse from the sibling script): source loading, samplers,
# quality/novelty selection, and the sample_XXX.pt writer.
from scripts.qwen3_design import explore_sampling as es

# ==================== Configuration ====================
MODEL_NAME = es.MODEL_NAME              # /home/kaihua/checkpoints/Qwen3-8B
THINKING_MODE = es.THINKING_MODE        # False (matches the training / inference harness)
DEFAULT_DEVICE = 0
POOL_SIZE = 100
# Trained soft prompts live under explore_training's history dir (READ-ONLY).
TRAIN_DIR = os.path.join(_PROJECT_ROOT, "_history_qwen3_design")
SOURCE_FOLDER = es.SOURCE_FOLDER
# Relative --output_dir values are resolved under here; absolute paths pass through unchanged.
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_qwen3_design", "_test")

# Sampler defaults = the parent explore_sampling.py tuned winner (mixed_smote, extrap, scale 1.0,
# k 3, norm-match ON, quality_keep 1.0 = pure farthest-point novelty), except the novelty pool
# multiplier: a persistent pool of 100 is 10x the parent's per-run 10, so a 5x oversample
# (500 candidates) matches the persona pool builder rather than the parent's 50x.
SAMPLER = es.SAMPLER                    # mixed_smote
MIXED_MODE = es.MIXED_MODE              # extrap
INTERP_RATIO = es.INTERP_RATIO          # 0.5 (only used with --mixed_mode both)
MAX_ANCHOR_WEIGHT = es.MAX_ANCHOR_WEIGHT
SEED = es.SEED                          # 42
NOVELTY_POOL_MULT = 5
NOVELTY_WHITEN_DIM = es.NOVELTY_WHITEN_DIM
NOVELTY_QUALITY_KEEP = es.NOVELTY_QUALITY_KEEP

# Zero-shot style probe (Phase SD). Fills the trained template's {user_prompt} request slot, so
# the soft prompt sits in its exact training harness; the question overrides the template's
# "write ad copy" instruction and asks for a style DESCRIPTION instead.
from scripts.qwen3_design.explore_training import STYLE_PROBE_QUESTION as PROBE_QUESTION
# Greedy, short: the pool's diversity comes from the sampled soft prompts, not from sampling the
# description; one or two sentences fit well inside 128 tokens.
SELFDESC_MAX_NEW_TOKENS = 128

_STRIP_CHARS = "\"'“”‘’《》"


def _clean_selfdesc(raw):
    """Collapse the decoded description to a compact single-line string."""
    text = " ".join(raw.strip().split())
    return text.strip().strip(_STRIP_CHARS).strip()


# ==================== Phase A: sample the soft-prompt pool (CPU) ====================


def sample_pool(output_dir, source_dir, source_folder, sampler, pool_size, scale, seed, k,
                max_anchor_weight, norm_match, mixed_mode, interp_ratio,
                novelty_pool_mult, novelty_whiten_dim, quality_keep):
    """Sample a pool of `pool_size` diverse STYLE soft prompts (begin/end fixed) and persist them
    as <output_dir>/soft_prompts/sample_XXX.pt + index.json via explore_sampling's writer.
    Returns (origins, sp_paths, prompt_template)."""
    records, X, begin, end, nvt, hidden, prompt_template = es.load_source_styles(source_dir)
    style_labels = [r["label"] for r in records]
    num_draw = pool_size * novelty_pool_mult
    print(f"[Main] Phase A: {len(records)} source styles [{nvt},{hidden}]; sampling {num_draw} "
          f"candidates via {sampler} -> farthest-point {pool_size}.")

    candidates, provenance, sampler_info = es.sample_candidates(
        X, style_labels, sampler, num_draw, scale, seed, k=k,
        max_anchor_weight=max_anchor_weight, norm_match=norm_match,
        mixed_mode=mixed_mode, interp_ratio=interp_ratio)

    # Optional recon quality pre-filter, then farthest-point novelty selection -> pool_size
    # (same ordering as the parent's run_exploration; quality_keep 1.0 = pure novelty).
    if quality_keep < 1.0:
        n_keep = max(pool_size, int(round(quality_keep * len(candidates))))
        qsel = es.quality_topk_indices(candidates, X, n_keep, pca_dim=es.exploration.PCA_DIM, seed=seed)
        candidates = candidates[qsel]
        provenance = [provenance[i] for i in qsel]
    sel = es.farthest_point_select(candidates, X, pool_size, whiten_dim=novelty_whiten_dim,
                                   seed=seed)
    candidates = candidates[sel]
    provenance = [provenance[i] for i in sel]
    sampler_info.update({"novelty_select": True, "novelty_pool_mult": novelty_pool_mult,
                         "novelty_pool_size": num_draw, "novelty_quality_keep": quality_keep,
                         "novelty_whiten_dim": min(novelty_whiten_dim, X.shape[0] - 1, X.shape[1]),
                         "pool_size": pool_size,
                         "purpose": "selfdesc_surrogate_pool"})

    nearest = es.nearest_original_styles(candidates, X, style_labels)
    sp_paths = es.save_sampled_prompts(output_dir, candidates, begin, end, provenance, nearest,
                                       nvt, hidden, sampler_info, source_folder, records,
                                       prompt_template)
    origins = [es._origin_str(provenance[i], i) for i in range(len(sp_paths))]
    print(f"[Main] Sampled {len(sp_paths)} styles -> {os.path.join(output_dir, es.SOFT_PROMPT_SUBDIR)}/")
    return origins, sp_paths, prompt_template


# ==================== Phase SD: soft prompt -> zero-shot style description (GPU) ====================


def decode_style_descriptions(device, sp_paths, prompt_template,
                              max_new_tokens=SELFDESC_MAX_NEW_TOKENS):
    """GREEDY-decode a zero-shot style self-description per sampled soft prompt. The probe prompt
    is the checkpoint's trained combined-prompt template (marker present, so the assembled
    soft_prompt_embeds splice in exactly as at inference) with the ad request replaced by
    PROBE_QUESTION -- NO trained anchor exists for this question (see module docstring)."""
    from models.qwen3_engine import Qwen3Inference

    print(f"[Main] Phase SD: loading Qwen3 on {device} to decode {len(sp_paths)} "
          f"zero-shot style descriptions ...")
    engine = Qwen3Inference(model_name=MODEL_NAME, device=device)
    engine.model.requires_grad_(False)
    engine.model.eval()

    descriptions = []
    for i, sp_path in enumerate(sp_paths):
        ckpt = Qwen3Inference.load_soft_prompt(sp_path)
        soft = ckpt["soft_prompt"]
        # Prefer the template saved inside the checkpoint (it is the training harness), same
        # precedence as the parent's workers; fall back to the source-level template.
        template = ckpt.get("prompt_template") or prompt_template
        # Same mechanics as the parent's inference: fill the {user_prompt} slot via str.replace
        # (str.format would choke on the marker's own braces).
        probe_prompt = template.replace("{user_prompt}", PROBE_QUESTION)
        gen = engine.generate(prompt=probe_prompt, thinking_mode=THINKING_MODE,
                              do_sample=False, max_new_tokens=max_new_tokens,
                              soft_prompt_embeds=soft)
        desc = _clean_selfdesc(gen["content"])
        descriptions.append(desc)
        print(f"  [sample {i:03d}] {desc[:90]}")

    # Release the GPU when done (the consumer pipeline is a separate process).
    del engine
    try:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass
    return descriptions


# ==================== Main ====================


def run(device, pool_size, source_folder, sampler, scale, seed, k, max_anchor_weight,
        norm_match, mixed_mode, interp_ratio, novelty_pool_mult, novelty_whiten_dim,
        quality_keep, selfdesc_max_new_tokens, output_dir):
    if scale is None:
        scale = es.SAMPLER_DEFAULTS[sampler]["scale"]
    if k is None:
        k = {"smote": es.SMOTE_NEIGHBORS,
             "mixed_smote": es.MIXED_SMOTE_NEIGHBORS}.get(sampler, es.K_ANCHORS)

    # os.path.join returns output_dir unchanged when it is absolute.
    output_dir = os.path.join(HISTORY_DIR, output_dir)
    os.makedirs(output_dir, exist_ok=True)
    source_dir = os.path.join(TRAIN_DIR, source_folder)

    print("=" * 60)
    print("Explored-style surrogate pool (soft prompt -> zero-shot self-description)")
    print("=" * 60)
    print(f"  Model: {MODEL_NAME} on cuda:{device}")
    print(f"  Soft prompt source: {source_dir} (read-only)")
    print(f"  Sampler: {sampler}  scale={scale}  k={k}  mixed_mode={mixed_mode}  "
          f"norm_match={norm_match}  seed={seed}")
    print(f"  Pool: {pool_size} (novelty x{novelty_pool_mult}, whiten_dim={novelty_whiten_dim}, "
          f"quality_keep={quality_keep})")
    print(f"  Probe: zero-shot, greedy, max_new_tokens={selfdesc_max_new_tokens}")
    print(f"  Output dir: {output_dir}")
    print("=" * 60)

    # Phase A: sample + persist the soft-prompt pool.
    origins, sp_paths, prompt_template = sample_pool(
        output_dir, source_dir, source_folder, sampler, pool_size, scale, seed, k,
        max_anchor_weight, norm_match, mixed_mode, interp_ratio,
        novelty_pool_mult, novelty_whiten_dim, quality_keep)

    # Phase SD: one greedy zero-shot description per pooled soft prompt.
    descriptions = decode_style_descriptions(f"cuda:{device}", sp_paths, prompt_template,
                                             selfdesc_max_new_tokens)
    sp_files = [os.path.basename(p) for p in sp_paths]
    pool_path = os.path.join(output_dir, es.SOFT_PROMPT_SUBDIR, "self_descriptions.json")
    with open(pool_path, "w", encoding="utf-8") as f:
        json.dump([{"pool_index": i, "soft_prompt": sp_files[i], "origin": origins[i],
                    "self_description": descriptions[i]} for i in range(len(sp_files))],
                  f, ensure_ascii=False, indent=2)

    n_empty = sum(1 for d in descriptions if not d)
    print("\n" + "=" * 60)
    print("Surrogate pool complete!")
    print(f"  Soft prompts: {len(sp_files)}  Empty descriptions: {n_empty}")
    print(f"  Pool: {pool_path}")
    print("=" * 60)


def parse_args():
    p = argparse.ArgumentParser(
        description="Build the explored-style surrogate pool for ProDesign ExpEnhance: sample "
                    "STYLE soft prompts from explore_training's distillates, then greedy-decode "
                    "a zero-shot design-style self-description per prompt (no split, no eval).")
    p.add_argument("--device", type=int, default=DEFAULT_DEVICE,
                   help=f"CUDA device for the Qwen3 decode (default: {DEFAULT_DEVICE})")
    p.add_argument("--pool_size", type=int, default=POOL_SIZE,
                   help=f"Number of sampled soft prompts / descriptions (default: {POOL_SIZE})")
    p.add_argument("--source_folder", type=str, default=SOURCE_FOLDER,
                   help=f"explore_training output folder under {TRAIN_DIR} (default: {SOURCE_FOLDER})")
    p.add_argument("--seed", type=int, default=SEED, help=f"Random seed (default: {SEED})")
    p.add_argument("--output_dir", type=str, default="surrogate_pool",
                   help=f"Output dir for soft_prompts/ (absolute path, or a name resolved under "
                        f"{HISTORY_DIR})")
    p.add_argument("--sampler", type=str, choices=list(es.SAMPLER_DEFAULTS.keys()), default=SAMPLER,
                   help=f"Style sampling strategy (default: {SAMPLER})")
    p.add_argument("--scale", type=float, default=None,
                   help="Exploration strength (default: per-sampler tuned; mixed_smote = "
                        f"{es.SAMPLER_DEFAULTS['mixed_smote']['scale']})")
    p.add_argument("--k", type=int, default=None,
                   help=f"mixed anchors (default {es.K_ANCHORS}); smote/mixed_smote neighbors "
                        f"(default {es.SMOTE_NEIGHBORS}/{es.MIXED_SMOTE_NEIGHBORS})")
    p.add_argument("--max_anchor_weight", type=float, default=MAX_ANCHOR_WEIGHT,
                   help=f"mixed: cap on any Dirichlet anchor weight (default: {MAX_ANCHOR_WEIGHT})")
    p.add_argument("--mixed_mode", type=str, choices=["interp", "extrap", "both"], default=MIXED_MODE,
                   help=f"mixed/mixed_smote variant (default: {MIXED_MODE})")
    p.add_argument("--interp_ratio", type=float, default=INTERP_RATIO,
                   help=f"--mixed_mode both: P(interp) per sample (default: {INTERP_RATIO})")
    p.add_argument("--no_norm_match", action="store_true",
                   help="Disable rescaling sampled styles to the originals' deviation norms "
                        "(default: norm-match ON, matching the parent)")
    p.add_argument("--novelty_pool_mult", type=int, default=NOVELTY_POOL_MULT,
                   help=f"Farthest-point candidate pool = this x pool_size (default: {NOVELTY_POOL_MULT})")
    p.add_argument("--novelty_whiten_dim", type=int, default=NOVELTY_WHITEN_DIM,
                   help=f"Whitened-PCA dim for the novelty distance space (default: {NOVELTY_WHITEN_DIM})")
    p.add_argument("--quality_keep", type=float, default=NOVELTY_QUALITY_KEEP,
                   help=f"Recon pre-filter keep-ratio before farthest-point selection "
                        f"(default: {NOVELTY_QUALITY_KEEP}; 1.0 = pure novelty, no pre-filter)")
    p.add_argument("--selfdesc_max_new_tokens", type=int, default=SELFDESC_MAX_NEW_TOKENS,
                   help=f"Greedy decode budget per description (default: {SELFDESC_MAX_NEW_TOKENS})")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(device=args.device, pool_size=args.pool_size, source_folder=args.source_folder,
        sampler=args.sampler, scale=args.scale, seed=args.seed, k=args.k,
        max_anchor_weight=args.max_anchor_weight, norm_match=not args.no_norm_match,
        mixed_mode=args.mixed_mode, interp_ratio=args.interp_ratio,
        novelty_pool_mult=args.novelty_pool_mult, novelty_whiten_dim=args.novelty_whiten_dim,
        quality_keep=args.quality_keep, selfdesc_max_new_tokens=args.selfdesc_max_new_tokens,
        output_dir=args.output_dir)
