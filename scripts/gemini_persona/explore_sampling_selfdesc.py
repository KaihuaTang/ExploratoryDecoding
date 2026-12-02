"""
explore_sampling_selfdesc.py -- Approach (1): soft-prompt -> self-description -> Gemini.

The soft-prompt sampling strategy of explore_sampling.py cannot be applied to the cloud
Gemini model directly (no soft-prompt injection). This variant bridges the two:

  Phase A  (CPU)   : sample N diverse persona STYLE soft prompts from explore_training's
                     distillates (begin/end fixed), exactly like explore_sampling.py.
  Phase SD (Qwen3) : for each sampled soft prompt, splice cat([begin, style, end]) into the
                     persona training system prompt and GREEDY-decode the self-introduction
                     (explore_probe_sampled_self_description.py). This turns each sampled soft
                     prompt into an explicit, human-readable persona DESCRIPTION.
  Phase B  (Gemini): feed each self-description to Gemini as the persona, exactly like
                     promptplus.py, to generate the final answer; then extract identity/style
                     and score validity/compliance via Gemini.
  Phase C          : utils/util_eval.evaluate_all -> evaluation.json + similarity cache.

So this is promptplus.py's persona pipeline whose persona POOL is the self-descriptions decoded
from sampled soft prompts (instead of an LLM-generated / interview pool).

Usage:
    conda activate vlm
    python scripts/gemini_persona/explore_sampling_selfdesc.py --num_samples 10 --split test
"""

import os
import sys
import json
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

# ---- paths: repo root (for `models`) + qwen3_persona (for explore_training / explore_sampling) ----
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_QWEN_PERSONA_DIR = os.path.join(_REPO_ROOT, "scripts", "qwen3_persona")
for _p in (_REPO_ROOT, _QWEN_PERSONA_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.gemini_engine import GeminiInference
from models.qwen3_engine import Qwen3Inference

# Shared soft-prompt machinery + the self-introduction harness (READ-ONLY reuse from qwen3_persona).
import explore_sampling as es
from explore_training import (
    SELF_DESCRIPTION_QUESTION, SYSTEM_PROMPT_TEMPLATE, MODEL_NAME as QWEN_MODEL, THINKING_MODE,
)

# ==================== Configuration ====================
GEMINI_MODEL = "gemini-3.5-flash"
NUM_SAMPLES = 10
POOL_SIZE = 100          # sample a pool of this many soft prompts; each question draws NUM_SAMPLES
DEFAULT_NUM_WORKERS = 8
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 100
SPLIT_SEED = 42
DEFAULT_VAL_REPEAT = 10

# Trained soft prompts live under the qwen3 history dir (READ-ONLY); results go under gemini's.
SOURCE_BASE = os.path.join(_REPO_ROOT, "_history_qwen3_persona")
SOURCE_FOLDER = "explore_training_K2_nvt8"   # K2_nvt8 = persona-test mixed_smote winner source
HISTORY_DIR = os.path.join(_REPO_ROOT, "_history_gemini_persona", "_test")
OUTPUT_FOLDER_TEMPLATE = "explore_sampling_selfdesc_persona_{sampler}_{tag}"

EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:7")

# Sampler defaults = the persona-test campaign winner (mixed_smote + novelty selection).
SAMPLER = "mixed_smote"
DEFAULT_SCALE = 1.0
SEED = 42
K_NEIGHBORS = 3
MAX_ANCHOR_WEIGHT = 0.5
MIXED_MODE = "extrap"
INTERP_RATIO = 0.5
NOVELTY_POOL_MULT = 5
NOVELTY_WHITEN_DIM = 32
NOVELTY_QUALITY_KEEP = 0.9

# Self-description decode (Phase SD): greedy, matching the probe (diversity comes from the
# sampled soft prompts, not from sampling the description).
SELFDESC_MAX_NEW_TOKENS = 256

PROMPT_JSON = os.path.join(_REPO_ROOT, "data", "raw", "persona-questions.json")

# Gemini persona-conditioning + downstream templates -- IDENTICAL to promptplus.py.
SYSTEM_PROMPT = (
    "You will role-play the following a character: {persona}\n\n"
    "Fully adopt that identity's perspective, tone, and stance to answer the user's question.\n\n"
    "Requirements:\n"
    "1. You must answer in the same language as the user's question (whatever language the "
    "question is in, answer in that same language);\n"
    "2. Directly give the answer from that identity's perspective; do not state or explain "
    "what identity you are playing."
)
PERSONA_EXTRACTION_TEMPLATE = (
    "Summarize, in a single short phrase, the responder's social identity or perspective "
    "style reflected in the following answer. Output only that identity/style name, with "
    "nothing else:\n\n{content}"
)
VALID_EVAL_TEMPLATE = (
    "Judge whether the following response is a valid, usable piece of text.\n\n"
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
    "Judge whether the following response is relevant to the question the user asked (i.e., "
    "whether it actually answers the question rather than going off-topic).\n\n"
    "User question: {user_prompt}\n\n"
    "Model output: {content}\n\n"
    "Scoring criteria:\n"
    "- 0: Irrelevant. It is off-topic, misses the point, or gives no substantive response to "
    "the question.\n"
    "- 1: Relevant. It does answer the question the user asked.\n\n"
    "Output only a single digit (0 or 1), with nothing else.\n"
    "Final score: "
)

_STRIP_CHARS = "\"'“”‘’《》"


def _clean_selfdesc(raw):
    """Collapse the self-introduction to a compact single-line persona description."""
    text = " ".join(raw.strip().split())
    return text.strip().strip(_STRIP_CHARS).strip()


# ==================== Phase SD: soft prompt -> self-description (Qwen3) ====================


def decode_self_descriptions(device, sp_paths, max_new_tokens=SELFDESC_MAX_NEW_TOKENS):
    """Greedy-decode the self-introduction for each sampled soft prompt (question-independent)."""
    print(f"[Main] Phase SD: loading Qwen3 on {device} to decode {len(sp_paths)} self-descriptions ...")
    engine = Qwen3Inference(model_name=QWEN_MODEL, device=device)
    engine.model.requires_grad_(False)
    engine.model.eval()

    descriptions = []
    for i, sp_path in enumerate(sp_paths):
        ckpt = Qwen3Inference.load_soft_prompt(sp_path)
        soft = ckpt["soft_prompt"]
        system_prompt = ckpt.get("system_prompt_template") or SYSTEM_PROMPT_TEMPLATE
        gen = engine.generate(
            prompt=SELF_DESCRIPTION_QUESTION, system_prompt=system_prompt,
            thinking_mode=THINKING_MODE, do_sample=False,
            max_new_tokens=max_new_tokens, soft_prompt_embeds=soft)
        desc = _clean_selfdesc(gen["content"])
        descriptions.append(desc)
        print(f"  [sample {i:03d}] {desc[:90]}")

    # Release the GPU before Phase B (pure Gemini).
    del engine
    try:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass
    return descriptions


# ==================== Phase B: Gemini persona conditioning (threads) ====================


def process_task(engine, task_id, user_prompt, sample_idx, persona, origin, soft_prompt_file,
                 temperature, top_p, top_k):
    """promptplus.py's persona pipeline with persona = the decoded self-description."""
    persona_system_prompt = SYSTEM_PROMPT.format(persona=persona)
    gen_result = engine.generate(
        prompt=user_prompt, do_sample=True,
        temperature=temperature, top_p=top_p, top_k=top_k,
        max_new_tokens=2048, system_prompt=persona_system_prompt, thinking_budget=0)
    if gen_result.get("error"):
        print(f"  [Task {task_id}, Sample {sample_idx}] Generation failed: {gen_result['error']}")
        return None
    content = gen_result["content"]
    print(f"  [Task {task_id}, Sample {sample_idx}] Content: {content[:60]}{'...' if len(content) > 60 else ''}")

    style_prompt = PERSONA_EXTRACTION_TEMPLATE.format(content=content)
    style_result = engine.generate(prompt=style_prompt, thinking_budget=0)
    style = style_result["content"].strip().strip(_STRIP_CHARS) if not style_result.get("error") else ""

    def _parse_binary(raw):
        for ch in raw:
            if ch in "01":
                return int(ch)
        return -1

    valid_prompt = VALID_EVAL_TEMPLATE.format(content=content)
    valid_result = engine.generate(prompt=valid_prompt, thinking_budget=0)
    valid_score = -1 if valid_result.get("error") else _parse_binary(valid_result["content"].strip())

    if valid_score <= 0:
        compliance_score = -1
    else:
        compliance_prompt = COMPLIANCE_EVAL_TEMPLATE.format(user_prompt=user_prompt, content=content)
        compliance_result = engine.generate(prompt=compliance_prompt, thinking_budget=0)
        compliance_score = -1 if compliance_result.get("error") else _parse_binary(compliance_result["content"].strip())

    final_score = -1 if (valid_score < 0 or compliance_score < 0) else valid_score * compliance_score
    print(f"  [Task {task_id}, Sample {sample_idx}] Valid: {valid_score}, Compliance: {compliance_score}, Final: {final_score}")

    return {
        "task_id": task_id,
        "sample_index": sample_idx,
        "system_prompt": persona_system_prompt,
        "prompt": user_prompt,
        "generated_style": origin,           # provenance of the sampled soft prompt
        "self_description": persona,         # the decoded persona used to condition Gemini
        "soft_prompt_path": soft_prompt_file,
        "content": content,
        "style": style,
        "valid_score": valid_score,
        "compliance_score": compliance_score,
        "final_score": final_score,
    }


# ==================== Main ====================


def load_questions(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [str(q).strip() for q in data]


def run_final_evaluation(output_dir, embed_device=EMBED_DEVICE):
    from utils import util_eval
    util_eval.EMBED_DEVICE = embed_device
    print("\n" + "=" * 60)
    print("Final Evaluation (utils/util_eval.py)")
    print("=" * 60)
    metrics = util_eval.evaluate_all(output_dir)
    for name, value in metrics.items():
        print(f"  {name}: {value}")
    with open(os.path.join(output_dir, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("=" * 60)
    return metrics


def _param_tag(temperature, top_p, top_k):
    def fmt(x):
        return ("%g" % x).replace(".", "")
    return f"t{fmt(temperature)}p{fmt(top_p)}k{fmt(top_k)}"


def default_output_folder(sampler, temperature, top_p, top_k):
    return OUTPUT_FOLDER_TEMPLATE.format(sampler=sampler, tag=_param_tag(temperature, top_p, top_k))


def sample_soft_prompts(output_dir, source_dir, sampler, pool_size, scale, seed, k,
                        novelty_pool_mult, novelty_whiten_dim, novelty_quality_keep,
                        mixed_mode, interp_ratio, max_anchor_weight):
    """Phase A: sample a POOL of `pool_size` diverse STYLE soft prompts (novelty selection ON).
    Each task later draws its own num_samples-subset from this pool."""
    records, X, begin, end, nvt, hidden, system_prompt_template = es.load_source_styles(source_dir)
    style_labels = [r["label"] for r in records]
    print(f"[Main] Phase A: {len(records)} source styles [{nvt},{hidden}]; sampling a pool of "
          f"{pool_size} via {sampler} (novelty pool x{novelty_pool_mult}).")

    num_draw = pool_size * novelty_pool_mult
    candidates, provenance, sampler_info = es.sample_candidates(
        X, style_labels, sampler, num_draw, scale, seed, k=k,
        max_anchor_weight=max_anchor_weight, norm_match=False,
        mixed_mode=mixed_mode, interp_ratio=interp_ratio)

    # Quality pre-filter (recon) then farthest-point novelty selection -> pool_size.
    if novelty_quality_keep < 1.0:
        n_keep = max(pool_size, int(round(novelty_quality_keep * len(candidates))))
        qsel = es.quality_topk_indices(candidates, X, n_keep, pca_dim=16, seed=seed)
        candidates = candidates[qsel]
        provenance = [provenance[i] for i in qsel]
    sel = es.farthest_point_select(candidates, X, pool_size, whiten_dim=novelty_whiten_dim, seed=seed)
    candidates = candidates[sel]
    provenance = [provenance[i] for i in sel]
    sampler_info.update({"novelty_select": True, "novelty_pool_mult": novelty_pool_mult,
                         "novelty_quality_keep": novelty_quality_keep, "pool_size": pool_size})

    nearest = es.nearest_original_styles(candidates, X, style_labels)
    sp_paths = es.save_sampled_prompts(output_dir, candidates, begin, end, provenance, nearest,
                                       nvt, hidden, sampler_info, SOURCE_FOLDER, records,
                                       system_prompt_template)
    origins = [es._origin_str(provenance[i], i) for i in range(pool_size)]
    return origins, sp_paths, sampler_info, len(records), candidates


def farthest_subset(vecs, k, seed):
    """Farthest-point sampling: pick k mutually-distant rows of `vecs` (a seeded random start
    gives a different diverse subset per task). Exploits the soft-prompt embedding structure that
    a text-only persona pool (promptplus) cannot."""
    import numpy as np
    n = len(vecs)
    if k >= n:
        return list(range(n))
    rng = np.random.RandomState(seed % (2 ** 32))
    start = int(rng.randint(n))
    selected = [start]
    d = np.linalg.norm(vecs - vecs[start], axis=1)
    for _ in range(k - 1):
        nxt = int(np.argmax(d))
        selected.append(nxt)
        d = np.minimum(d, np.linalg.norm(vecs - vecs[nxt], axis=1))
    return selected


def run(device, num_workers, num_samples, pool_size, sampler, source_folder, scale, seed, k,
        temperature, top_p, top_k, split, val_repeat, output_folder, skip_eval,
        novelty_pool_mult, novelty_whiten_dim, novelty_quality_keep, mixed_mode, interp_ratio,
        max_anchor_weight, selfdesc_max_new_tokens, per_task_select="random", max_prompts=None):
    pool_size = max(pool_size, num_samples)  # the pool must be at least num_samples
    if output_folder is None:
        output_folder = default_output_folder(sampler, temperature, top_p, top_k)
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    os.makedirs(output_dir, exist_ok=True)
    source_dir = os.path.join(SOURCE_BASE, source_folder)

    questions = load_questions(PROMPT_JSON)
    total_q = len(questions)
    prompt_items = list(enumerate(questions))
    if split in ("val", "test"):
        shuffled = list(prompt_items)
        random.Random(SPLIT_SEED).shuffle(shuffled)
        n_val = round(0.1 * len(shuffled))
        prompt_items = shuffled[:n_val] if split == "val" else shuffled[n_val:]
    elif split != "all":
        raise ValueError(f"Unknown --split {split!r}")
    if max_prompts is not None:
        prompt_items = prompt_items[:max_prompts]  # fast subset screening (first-N test tasks)
    num_selected = len(prompt_items)
    if split == "val" and val_repeat > 1:
        prompt_items = [(tid + r * total_q, q) for r in range(val_repeat) for tid, q in prompt_items]
    num_prompts = len(prompt_items)

    print("=" * 60)
    print("Explore-Sampling (Approach 1: soft prompt -> self-description -> Gemini)")
    print("=" * 60)
    print(f"  Qwen3 (self-desc): {QWEN_MODEL} on cuda:{device}")
    print(f"  Gemini (content):  {GEMINI_MODEL}  workers={num_workers}")
    print(f"  Source soft prompts: {source_dir} (read-only)")
    print(f"  Sampler: {sampler}  scale={scale}  k={k}  novelty x{novelty_pool_mult}")
    print(f"  Questions: {num_selected} ({split})  Pool size: {pool_size}  Samples/question: {num_samples}")
    print(f"  Output dir: {output_dir}")
    print("=" * 60)

    # Phase A: sample a POOL of pool_size soft prompts.
    origins, sp_paths, sampler_info, n_source, pool_vecs = sample_soft_prompts(
        output_dir, source_dir, sampler, pool_size, scale, seed, k,
        novelty_pool_mult, novelty_whiten_dim, novelty_quality_keep,
        mixed_mode, interp_ratio, max_anchor_weight)

    # Phase SD: decode one self-description per pooled soft prompt (greedy, question-independent).
    descriptions = decode_self_descriptions(f"cuda:{device}", sp_paths, selfdesc_max_new_tokens)
    sp_files = [os.path.basename(p) for p in sp_paths]
    with open(os.path.join(output_dir, "soft_prompts", "self_descriptions.json"),
              "w", encoding="utf-8") as f:
        json.dump([{"pool_index": i, "soft_prompt": sp_files[i], "origin": origins[i],
                    "self_description": descriptions[i]} for i in range(pool_size)],
                  f, ensure_ascii=False, indent=2)

    # Phase B: each question draws its OWN num_samples-subset from the pool (seeded per task,
    # like promptplus.py), then Gemini generates one answer per (question, drawn self-description).
    pool = list(zip(descriptions, origins, sp_files))  # pool_size entries
    all_tasks = []
    for task_id, user_prompt in prompt_items:
        if per_task_select == "farthest":
            # Pick the num_samples most mutually-distant personas (seeded start -> varies per task).
            idxs = farthest_subset(pool_vecs, num_samples, seed + task_id)
        else:
            idxs = random.Random(seed + task_id).sample(range(pool_size), num_samples)
        for sample_idx, pi in enumerate(idxs, 1):
            persona, origin, sp_file = pool[pi]
            all_tasks.append((task_id, user_prompt, sample_idx, persona, origin, sp_file))
    print(f"\n[Main] Phase B: Gemini generating {len(all_tasks)} (question, self-description) pairs ...")

    engine = GeminiInference(model_name=GEMINI_MODEL)
    all_results = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(process_task, engine, tid, q, sidx, persona, origin, spf,
                            temperature, top_p, top_k): (tid, sidx)
            for (tid, q, sidx, persona, origin, spf) in all_tasks
        }
        for future in as_completed(futures):
            tid, sidx = futures[future]
            try:
                r = future.result()
                if r is not None:
                    all_results.append(r)
            except Exception as e:
                print(f"[Main] Task {tid}, Sample {sidx} failed: {e}")

    # Group & save (promptplus persona schema + provenance).
    task_results = {}
    for r in all_results:
        task_results.setdefault(r["task_id"], []).append(r)

    for task_id, user_prompt in prompt_items:
        samples = task_results.get(task_id, [])
        samples.sort(key=lambda x: x["sample_index"])
        styles = [s["style"] for s in samples]
        unique_styles = list(set(styles))
        style_counts = {}
        for s in styles:
            style_counts[s] = style_counts.get(s, 0) + 1
        style_counts_sorted = dict(sorted(style_counts.items(), key=lambda x: x[1], reverse=True))
        valid_scores = [s["valid_score"] for s in samples]
        compliance_scores = [s["compliance_score"] for s in samples]
        final_scores = [s["final_score"] for s in samples]
        output_data = {
            "config": {
                "model": GEMINI_MODEL,
                "qwen_model": QWEN_MODEL,
                "approach": "selfdesc",
                "conditioning": "sampled_soft_prompt_selfdescription",
                "source_folder": source_folder,
                "num_source_styles": n_source,
                "sampler": sampler,
                "sampler_config": sampler_info,
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": user_prompt,
                "num_samples": num_samples,
                "split": split,
            },
            "statistics": {
                "total_samples": len(samples),
                "self_descriptions": [s["self_description"] for s in samples],
                "pregenerated_styles": [s["generated_style"] for s in samples],
                "unique_styles_count": len(unique_styles),
                "unique_styles": unique_styles,
                "style_distribution": style_counts_sorted,
                "valid_distribution": {"0": valid_scores.count(0), "1": valid_scores.count(1), "invalid": valid_scores.count(-1)},
                "compliance_distribution": {"0": compliance_scores.count(0), "1": compliance_scores.count(1), "invalid": compliance_scores.count(-1)},
                "final_distribution": {"0": final_scores.count(0), "1": final_scores.count(1), "invalid": final_scores.count(-1)},
            },
            "samples": samples,
        }
        with open(os.path.join(output_dir, f"task_{task_id:03d}.json"), "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("Approach 1 (self-description) complete!")
    print(f"  Questions: {num_prompts}  Samples collected: {len(all_results)}")
    print(f"  Results: {output_dir}")
    print("=" * 60)

    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=EMBED_DEVICE)


def parse_args():
    p = argparse.ArgumentParser(description="Approach 1: soft prompt -> self-description -> Gemini")
    p.add_argument("--device", type=int, default=1, help="CUDA device for the Qwen3 self-description decode (avoid GPU0)")
    p.add_argument("--num_workers", type=int, default=DEFAULT_NUM_WORKERS)
    p.add_argument("--num_samples", type=int, default=NUM_SAMPLES, help="Samples (drawn from the pool) per question")
    p.add_argument("--pool_size", type=int, default=POOL_SIZE,
                   help="Size of the sampled soft-prompt pool; each question draws num_samples from it")
    p.add_argument("--sampler", type=str, default=SAMPLER)
    p.add_argument("--source_folder", type=str, default=SOURCE_FOLDER)
    p.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--k", type=int, default=K_NEIGHBORS)
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--top_p", type=float, default=DEFAULT_TOP_P)
    p.add_argument("--top_k", type=int, default=DEFAULT_TOP_K)
    p.add_argument("--split", type=str, choices=["all", "val", "test"], default="all")
    p.add_argument("--val_repeat", type=int, default=DEFAULT_VAL_REPEAT)
    p.add_argument("--output_folder", type=str, default=None)
    p.add_argument("--skip_eval", action="store_true")
    p.add_argument("--novelty_pool_mult", type=int, default=NOVELTY_POOL_MULT)
    p.add_argument("--novelty_whiten_dim", type=int, default=NOVELTY_WHITEN_DIM)
    p.add_argument("--novelty_quality_keep", type=float, default=NOVELTY_QUALITY_KEEP)
    p.add_argument("--mixed_mode", type=str, default=MIXED_MODE)
    p.add_argument("--interp_ratio", type=float, default=INTERP_RATIO)
    p.add_argument("--max_anchor_weight", type=float, default=MAX_ANCHOR_WEIGHT)
    p.add_argument("--selfdesc_max_new_tokens", type=int, default=SELFDESC_MAX_NEW_TOKENS)
    p.add_argument("--num_prompts", type=int, default=None,
                   help="Limit to the first N test questions (fast subset screening; default: all).")
    p.add_argument("--per_task_select", type=str, choices=["random", "farthest"], default="random",
                   help="How each question draws its num_samples from the pool: 'random' (like "
                        "promptplus) or 'farthest' (max mutual distance in soft-prompt embedding "
                        "space -- a structural advantage over text-only persona pools).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(device=args.device, num_workers=args.num_workers, num_samples=args.num_samples,
        pool_size=args.pool_size,
        sampler=args.sampler, source_folder=args.source_folder, scale=args.scale, seed=args.seed,
        k=args.k, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        split=args.split, val_repeat=args.val_repeat, output_folder=args.output_folder,
        skip_eval=args.skip_eval, novelty_pool_mult=args.novelty_pool_mult,
        novelty_whiten_dim=args.novelty_whiten_dim, novelty_quality_keep=args.novelty_quality_keep,
        mixed_mode=args.mixed_mode, interp_ratio=args.interp_ratio,
        max_anchor_weight=args.max_anchor_weight, selfdesc_max_new_tokens=args.selfdesc_max_new_tokens,
        per_task_select=args.per_task_select, max_prompts=args.num_prompts)
