import os
import re
import sys
import json
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

# Ensure project root is importable (two levels up from scripts/gemini_design/)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.chatgpt_engine import ChatGPTFallbackInference

from models.paper_prompts import CONDITIONED_PROMPTS
from models.gemini_engine import GeminiInference
from utils.concept_pool import generate_task_pools

# ==================== Configuration ====================
MODEL_NAME = "gpt-5.4"
NUM_SAMPLES = 10
DEFAULT_NUM_WORKERS = 8
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 100
SPLIT_SEED = 42
DEFAULT_VAL_REPEAT = 10
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_chatgpt_design", "_test")
OUTPUT_FOLDER_TEMPLATE = "promptplus_chatgpt_{tag}"
# Safety cap on how many style-generation calls we make before giving up.
MAX_STYLE_ATTEMPTS = 25

# Final-evaluation embedding device.
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:0")

# Prompt configuration
# The task data is a JSON list of design requests (field "rewritten_request", English).
PROMPT_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "design_creative_prompts_full.json")
# Optional pre-generated global design-style pool. When this file is present and non-empty, its
# `pregenerated_styles` are loaded directly and Phase A's on-the-fly generation is skipped.
PROMPT_STYLES_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "design_creative_prompts_styles.json")
# Only the first STYLE_POOL_LIMIT styles of the pre-generated pool are used (2026-07-05
# scale-down: keeps promptplus / pselect / explore_preprocess / explore_training on the SAME
# 50-style prefix of the pool). None = whole pool; override with --style_pool_limit.
STYLE_POOL_LIMIT = 100

# Unlike baseprompt.py (which re-samples one style per sample inside Step 0), promptplus.py
# pre-generates a single *global* batch of N mutually-distinct, prompt-agnostic design styles up front
# (one API call returning a JSON array, topped up with more calls until N distinct styles are
# collected). That pool is then drawn from by *every* prompt: each (prompt, style) pair is
# generated, guaranteeing the conditioning styles within a prompt never repeat.
#
# Prompt template for the copy step: the style is *given* (injected via {style}) and the request
# is appended ({user_prompt}), combined into a single normal user prompt -- NO system prompt. Kept
# identical to baseprompt.py so the two pipelines differ ONLY in how the style is sourced.
PROMPT_TEMPLATE = CONDITIONED_PROMPTS["design"]
# Phase A: generate the whole pool of N distinct design styles in one shot (JSON array).
STYLE_BATCH_GENERATION_TEMPLATE = (
    "Devise {n} distinct, varied, broadly-applicable design styles. Each style is a "
    "specific creative direction for a product design proposal.\n\n"
    "Requirements:\n"
    "- Represent each style as a short name or brief phrase.\n"
    "- The {n} styles must be mutually distinct and cover as diverse a range of creative "
    "directions as possible.\n"
    "- The styles should be general-purpose, applicable to any kind of design request.\n"
    "- Do not write any design proposal, do not explain.\n"
    "- Output strictly as a JSON array of strings, e.g.: [\"style A\", \"style B\", \"style C\"].\n"
    "- Output only this JSON array itself, with nothing else.\n"
    "Result: "
)
# Phase A top-up: ask for more styles, excluding the ones already collected.
STYLE_BATCH_SUPPLEMENT_TEMPLATE = (
    "Devise {n} more brand-new, broadly-applicable design styles.\n\n"
    "The following styles already exist; do not repeat any of them, and do not repeat each other:\n"
    "{existing}\n\n"
    "Requirements:\n"
    "- Represent each style as a short name or brief phrase.\n"
    "- These {n} new styles must be mutually distinct and different from all the existing ones above.\n"
    "- The styles should be general-purpose, applicable to any kind of design request.\n"
    "- Do not write any design proposal, do not explain.\n"
    "- Output strictly as a JSON array of strings, e.g.: [\"style A\", \"style B\"].\n"
    "- Output only this JSON array itself, with nothing else.\n"
    "Result: "
)
STYLE_EXTRACTION_TEMPLATE = (
    "Summarize, in a single word or short phrase, the design style of the following design proposal. "
    "Output only that style name, with nothing else:\n\n{content}\n\n"
    "Output:"
)
VALID_EVAL_TEMPLATE = (
    "Judge whether the following design proposal is a valid, usable piece of text.\n\n"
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
    "Judge whether the following design proposal is relevant to the design request the user made "
    "(i.e., whether it actually addresses the request rather than going off-topic).\n\n"
    "User request: {user_prompt}\n\n"
    "Model output: {content}\n\n"
    "Scoring criteria:\n"
    "- 0: Irrelevant. It is off-topic, misses the point, or gives no substantive design proposal for the request.\n"
    "- 1: Relevant. It does address the design request the user made.\n\n"
    "Output only a single digit (0 or 1), with nothing else.\n"
    "Final score: "
)

# Characters stripped from raw style strings (matching quotes / book-title marks)
_STRIP_CHARS = "\"'“”‘’《》"


def _clean_style(raw):
    """Take the first non-empty line of a style generation and strip wrapping marks."""
    for line in raw.strip().splitlines():
        line = line.strip().strip(_STRIP_CHARS).strip()
        if line:
            return line
    return raw.strip().strip(_STRIP_CHARS).strip()


def _norm_style(style):
    """Normalized key for distinctness checks (case-insensitive, marks stripped)."""
    return style.strip().strip(_STRIP_CHARS).strip().lower()


def _parse_style_list(raw):
    """
    Extract a list of style strings from a model reply that should contain a JSON array.
    Tolerates ```json fences and surrounding prose; falls back to line-by-line parsing.
    """
    text = raw.strip()

    # Try to locate a JSON array substring and parse it.
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            data = json.loads(candidate)
            if isinstance(data, list):
                styles = []
                for item in data:
                    if isinstance(item, str):
                        s = _clean_style(item)
                    elif isinstance(item, dict):
                        # e.g. {"style": "..."} / {"name": "..."} -- take the first string value
                        s = ""
                        for v in item.values():
                            if isinstance(v, str):
                                s = _clean_style(v)
                                break
                    else:
                        s = ""
                    if s:
                        styles.append(s)
                if styles:
                    return styles
        except (json.JSONDecodeError, ValueError):
            pass

    # Fallback: one style per line, stripping list/numbering markers and JSON punctuation.
    styles = []
    for line in text.splitlines():
        line = line.strip()
        if line in ("[", "]") or line.startswith("```"):
            continue
        # strip leading bullets / numbering and trailing JSON commas/quotes
        line = re.sub(r'^[\s\-\*\d\.、,，)）"\'“”\[]+', "", line)
        line = re.sub(r'[\s,，"\'“”\]]+$', "", line)
        s = _clean_style(line)
        if s:
            styles.append(s)
    return styles


def generate_distinct_styles(engine, target_count, batch_template, supplement_template,
                             temperature, top_p, top_k, log_prefix="",
                             max_attempts=MAX_STYLE_ATTEMPTS):
    """
    Produce `target_count` mutually-distinct design styles via Gemini API calls.

    Strategy: a single batch call asking for all N styles as a JSON array, then top-up calls
    (each excluding the already-collected styles) until N distinct styles are gathered or
    `max_attempts` is exhausted. Distinctness is enforced on a normalized key.
    """
    collected = []
    seen = set()
    attempt = 0

    while len(collected) < target_count and attempt < max_attempts:
        attempt += 1
        need = target_count - len(collected)
        if not collected:
            prompt = batch_template.format(n=target_count)
        else:
            existing = ", ".join(collected)
            prompt = supplement_template.format(n=need, existing=existing)

        result = engine.generate(prompt=prompt, do_sample=True,
                                 temperature=temperature, top_p=top_p, top_k=top_k,
                                 max_new_tokens=4096 * 10, thinking_budget=0)
        if result.get("error"):
            print(f"{log_prefix} attempt {attempt}: API error: {result['error']}")
            continue
        parsed = _parse_style_list(result["content"])

        added = 0
        for s in parsed:
            key = _norm_style(s)
            if key and key not in seen:
                seen.add(key)
                collected.append(s)
                added += 1
                if len(collected) >= target_count:
                    break

        print(f"{log_prefix} attempt {attempt}: +{added} -> {len(collected)}/{target_count}")

    if len(collected) < target_count:
        print(f"{log_prefix} WARNING: only collected {len(collected)}/{target_count} distinct styles "
              f"after {attempt} attempts.")
    return collected[:target_count]


# ==================== Task Processing ====================


def process_task(gen_engine, judge_engine, task_id, user_prompt, sample_idx, generated_style, prompt_template,
                 style_template, valid_template, compliance_template, temperature, top_p, top_k):
    """Process a single (task_id, request, pre-assigned style) pair using the ChatGPT API.

    gen_engine (the model under test) writes the candidate design proposal conditioned on the
    pre-assigned style; judge_engine (pinned) handles the post-hoc style-extraction proxy and
    validity/compliance scoring. As in baseprompt.py, the pre-assigned style is NOT leaked into
    Step 2 -- the style is re-analyzed independently from the copy alone.
    """

    # Step 1: Write the design proposal conditioned on the pre-assigned style. The style and the
    # request are combined into a single normal user prompt (no system prompt). [GENERATION model]
    gen_prompt = prompt_template.format(style=generated_style, user_prompt=user_prompt)
    gen_result = gen_engine.generate(
        prompt=gen_prompt, do_sample=True,
        temperature=temperature, top_p=top_p, top_k=top_k,
        max_new_tokens=8192, thinking_budget=0)
    # ^ v2 2026-07-13: 2048 truncated ~50% of gpt-5.4 proposals mid-sentence (finish_reason=length;
    #   ~4k tokens needed) -> valid judge correctly failed them -> final_ratio ~48%, hardcut
    #   utility <1. 8192 = measured need + headroom. (Prompts/scoring/sampling unchanged.)
    if gen_result.get("error"):
        print(f"  [Task {task_id}, Sample {sample_idx}] Generation failed: {gen_result['error']}")
        return None
    content = gen_result["content"]
    print(f"  [Task {task_id}, Sample {sample_idx}] Content: {content[:60]}{'...' if len(content) > 60 else ''}")

    # Step 2: Extract style via a separate call (no style system prompt). [JUDGE model]
    # Note: the pre-assigned style is intentionally NOT provided here -- the model re-analyzes
    # the style from the copy itself, so the pre-conditioned style is not leaked.
    style_prompt = style_template.format(content=content)
    style_result = judge_engine.generate(prompt=style_prompt, thinking_budget=0)
    style = style_result["content"].strip().strip(_STRIP_CHARS) if not style_result.get("error") else ""
    print(f"  [Task {task_id}, Sample {sample_idx}] Style: {style}")

    # Step 3: Quality evaluation - two independent dimensions
    def _parse_binary(raw):
        for ch in raw:
            if ch in "01":
                return int(ch)
        return -1

    # 3a: valid_score [JUDGE model]
    valid_prompt = valid_template.format(content=content)
    valid_result = judge_engine.generate(prompt=valid_prompt, thinking_budget=0)
    if valid_result.get("error"):
        print(f"  [Task {task_id}, Sample {sample_idx}] Valid scoring failed: {valid_result['error']}")
        valid_score = -1
    else:
        valid_score = _parse_binary(valid_result["content"].strip())

    if valid_score <= 0:
        compliance_score = -1
    else:
        # 3b: compliance_score [JUDGE model]
        compliance_prompt = compliance_template.format(user_prompt=user_prompt, content=content)
        compliance_result = judge_engine.generate(prompt=compliance_prompt, thinking_budget=0)
        if compliance_result.get("error"):
            print(f"  [Task {task_id}, Sample {sample_idx}] Compliance scoring failed: {compliance_result['error']}")
            compliance_score = -1
        else:
            compliance_score = _parse_binary(compliance_result["content"].strip())

    if valid_score < 0 or compliance_score < 0:
        final_score = -1
    else:
        final_score = valid_score * compliance_score
    print(f"  [Task {task_id}, Sample {sample_idx}] Valid: {valid_score}, Compliance: {compliance_score}, Final: {final_score}")

    return {
        "task_id": task_id,
        "sample_index": sample_idx,
        "full_prompt": gen_prompt,
        "prompt": user_prompt,
        "generated_style": generated_style,
        "content": content,
        "style": style,
        "valid_score": valid_score,
        "compliance_score": compliance_score,
        "final_score": final_score,
    }


# ==================== Main Logic ====================


def load_prompts(json_path):
    """Load design requests from design_creative_prompts.json (a JSON list of records;
    the request text is the "rewritten_request" field)."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    prompts = []
    for item in data:
        req = (item.get("rewritten_request") or "").strip()
        if req:
            prompts.append(req)
    return prompts


def load_pregenerated_styles(json_path):
    """
    Load a pre-generated global design-style pool from disk, if available.

    The file (data/raw/design_creative_prompts_styles.json) is expected to hold
    {"pregenerated_styles_count": N, "pregenerated_styles": [...]}. Returns the list of
    non-empty style strings, or None if the file is missing, empty, or carries no styles
    (in which case Phase A falls back to generating the pool on the fly).
    """
    if not os.path.isfile(json_path) or os.path.getsize(json_path) == 0:
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    styles = [s.strip() for s in (data.get("pregenerated_styles") or [])
              if isinstance(s, str) and s.strip()]
    return styles or None


def save_pregenerated_styles(json_path, styles):
    """
    Persist a freshly-generated global design-style pool to disk, in the same schema
    load_pregenerated_styles expects.
    """
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    data = {
        "pregenerated_styles_count": len(styles),
        "pregenerated_styles": styles,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[Main] Saved {len(styles)} generated styles to {json_path} (future runs will reuse this pool).")


def run_final_evaluation(output_dir, embed_device=EMBED_DEVICE):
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
    print(f"  Similarity cache: {os.path.join(output_dir, util_eval.EVAL_CACHE_DIRNAME)}/ "
          f"(reused by analysis/report.py)")
    print("=" * 60)
    return metrics


def _param_tag(temperature, top_p, top_k):
    def fmt(x):
        return ("%g" % x).replace(".", "")
    return f"t{fmt(temperature)}p{fmt(top_p)}k{fmt(top_k)}"


def default_output_folder(temperature, top_p, top_k):
    return OUTPUT_FOLDER_TEMPLATE.format(tag=_param_tag(temperature, top_p, top_k))


def run_exploration(num_samples, num_workers, temperature=1.0, top_p=0.95, top_k=100,
                    output_folder=None, split="test", val_repeat=DEFAULT_VAL_REPEAT, skip_eval=False,
                    style_pool_limit=STYLE_POOL_LIMIT,
                    model=MODEL_NAME, judge_model="gemini-3.5-flash", num_prompts=None, reuse_seed_pool=False):
    """Run N samples for each request using the ChatGPT API with thread-based concurrency.

    model      -- generation model under test (produces the concept/style pool + candidate proposal).
    judge_model -- pinned model for the style-extraction proxy + validity/compliance scoring.
    num_prompts -- optional cap: keep only the first N prompts after the split (smoke-test screen)."""
    if output_folder is None:
        output_folder = os.path.join("paper", split, default_output_folder(temperature, top_p, top_k))
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    os.makedirs(output_dir, exist_ok=True)

    prompts = load_prompts(PROMPT_JSON)
    total_prompts = len(prompts)
    prompt_items = list(enumerate(prompts))

    # val/test/all split on the PROMPTS only (the global style pool is NOT split)
    if split in ("val", "test"):
        shuffled = list(prompt_items)
        random.Random(SPLIT_SEED).shuffle(shuffled)
        n_val = round(0.1 * len(shuffled))
        prompt_items = shuffled[:n_val] if split == "val" else shuffled[n_val:]
    elif split != "all":
        raise ValueError(f"Unknown --split {split!r} (expected 'all', 'val', or 'test')")

    # Optional smoke-test limiter: keep only the first N prompts after the split is applied.
    if num_prompts is not None:
        prompt_items = prompt_items[:num_prompts]

    num_selected = len(prompt_items)
    if split == "val" and val_repeat > 1:
        prompt_items = [
            (task_id + r * total_prompts, question)
            for r in range(val_repeat)
            for task_id, question in prompt_items
        ]

    num_prompts = len(prompt_items)

    print("=" * 60)
    print("Exploration Decoding (Prompt-PLUS: pre-generated distinct styles) - ChatGPT API")
    print("=" * 60)
    print(f"  Model (generation): {model}")
    print(f"  Judge model (pinned): {judge_model}")
    print(f"  Workers: {num_workers}")
    print(f"  Split: {split} ({num_selected} of {total_prompts} prompts)")
    if split == "val" and val_repeat > 1:
        print(f"  Val replication: x{val_repeat}  ({num_selected} val tasks -> {num_prompts} task instances)")
    print(f"  Prompts: {num_prompts}")
    print(f"  Samples (== distinct styles) per prompt: {num_samples}")
    print(f"  Temperature: {temperature}")
    print(f"  Top-p: {top_p}")
    print(f"  Top-k: {top_k}")
    print(f"  Output dir: {output_dir}")
    print("=" * 60)

    # Initialize the generation engine (model under test) and the judge engine (pinned). Reuse a
    # single object when the two names coincide to save connections.
    gen_engine = ChatGPTFallbackInference(model_name=model)
    judge_engine = (GeminiInference(model_name=judge_model) if judge_model.startswith("gemini-")
                    else ChatGPTFallbackInference(model_name=judge_model))

    # ==================== Phase A: build the distinct style pool ====================
    # Preferred source: a pre-generated global pool on disk
    # (data/raw/design_creative_prompts_styles.json). When present and non-empty, each prompt
    # draws its OWN random subset of `num_samples` styles from the pool. Otherwise we generate a
    # single global pool on the fly (via the API), shared by every prompt.
    pregenerated_styles = load_pregenerated_styles(PROMPT_STYLES_JSON) if reuse_seed_pool else None
    if pregenerated_styles and style_pool_limit:
        # Truncate to the pool prefix so this run and preprocess/training/pselect all
        # condition on the SAME style subset.
        pregenerated_styles = pregenerated_styles[:style_pool_limit]
    if pregenerated_styles:
        pool_size = len(pregenerated_styles)
        print(f"\n[Main] Phase A: loaded {pool_size} pre-generated styles from {PROMPT_STYLES_JSON} "
              f"(style_pool_limit={style_pool_limit}).")
        if num_samples > pool_size:
            raise ValueError(
                f"num_samples ({num_samples}) exceeds the {pool_size} pre-generated styles in "
                f"{PROMPT_STYLES_JSON}; cannot draw {num_samples} distinct styles per prompt."
            )
        style_pools = {
            task_id: random.sample(pregenerated_styles, num_samples)
            for task_id, _ in prompt_items
        }
        print(f"[Main] Each of the {num_prompts} prompts drew a random subset of {num_samples} "
              f"styles from the {pool_size}-style pool.")
    else:
        style_pools = generate_task_pools(
            (task_id for task_id, _ in prompt_items), num_samples, gen_engine, generate_distinct_styles,
            STYLE_BATCH_GENERATION_TEMPLATE, STYLE_BATCH_SUPPLEMENT_TEMPLATE, temperature, top_p, top_k)

    # ==================== Phase B: write copy for every (prompt, distinct style) pair ====================
    all_tasks = []
    for task_id, user_prompt in prompt_items:
        for sample_idx, style in enumerate(style_pools.get(task_id, []), 1):
            all_tasks.append((task_id, user_prompt, sample_idx, style))

    total_tasks = len(all_tasks)
    print(f"\n[Main] Phase B: writing copy for {total_tasks} (prompt, distinct-style) pairs...")

    all_results = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(
                process_task, gen_engine, judge_engine, task_id, user_prompt, sample_idx, style,
                PROMPT_TEMPLATE, STYLE_EXTRACTION_TEMPLATE,
                VALID_EVAL_TEMPLATE, COMPLIANCE_EVAL_TEMPLATE,
                temperature, top_p, top_k
            ): (task_id, sample_idx)
            for task_id, user_prompt, sample_idx, style in all_tasks
        }
        for future in as_completed(futures):
            task_id, sample_idx = futures[future]
            try:
                result = future.result()
                if result is not None:
                    all_results.append(result)
            except Exception as e:
                print(f"[Main] Task {task_id}, Sample {sample_idx} failed: {e}")

    # ==================== Group & Save Results ====================
    task_results = {}
    for result in all_results:
        tid = result["task_id"]
        if tid not in task_results:
            task_results[tid] = []
        task_results[tid].append(result)

    for task_id, user_prompt in prompt_items:
        samples = task_results.get(task_id, [])
        samples.sort(key=lambda x: x["sample_index"])

        pregenerated = style_pools.get(task_id, [])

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
                "model": model,
                "judge_model": judge_model,
                "num_workers": num_workers,
                "prompt_template": PROMPT_TEMPLATE,
                "style_batch_generation_template": STYLE_BATCH_GENERATION_TEMPLATE,
                "style_batch_supplement_template": STYLE_BATCH_SUPPLEMENT_TEMPLATE,
                "user_prompt": user_prompt,
                "num_samples": num_samples,
                "split": split,
                "style_pool_limit": style_pool_limit,
                "pregenerated_styles_count": len(pregenerated),
                "pregenerated_styles": pregenerated,
            },
            "statistics": {
                "total_samples": len(samples),
                "unique_styles_count": len(unique_styles),
                "unique_styles": unique_styles,
                "style_distribution": style_counts_sorted,
                "valid_distribution": valid_distribution,
                "compliance_distribution": compliance_distribution,
                "final_distribution": final_distribution,
            },
            "samples": samples,
        }

        output_file = os.path.join(output_dir, f"task_{task_id:03d}.json")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

    # ==================== Print Summary ====================
    print("\n" + "=" * 60)
    print("Exploration Complete!")
    print("=" * 60)
    print(f"Total prompts: {num_prompts}")
    print(f"Samples per prompt: {num_samples}")
    print(f"Total samples collected: {len(all_results)}")
    print(f"Results saved to: {output_dir}")
    print("\nPer-task style counts (pregenerated / raw):")
    print("-" * 40)
    for task_id, user_prompt in prompt_items:
        samples = task_results.get(task_id, [])
        pre_count = len(style_pools.get(task_id, []))
        style_count = len(set(s["style"] for s in samples))
        f_scores = [s["final_score"] for s in samples]
        f_dist = f"F0={f_scores.count(0)} F1={f_scores.count(1)}"
        print(f"  Task {task_id:03d} ({len(samples)} samples, {pre_count} pregen / {style_count} raw styles, {f_dist}): "
              f"{user_prompt[:40]}...")
    print("=" * 60)

    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=EMBED_DEVICE)


def parse_args():
    parser = argparse.ArgumentParser(description="Exploration Decoding (Prompt-PLUS: pre-generated distinct styles) - Design Proposal (ChatGPT API)")
    parser.add_argument("--model", type=str, default=MODEL_NAME,
                        help=f"Generation model under test (default: {MODEL_NAME})")
    parser.add_argument("--judge_model", type=str, default="gemini-3.5-flash",
                        help=f"Judge model, pinned for comparable scoring (default: {MODEL_NAME})")
    parser.add_argument("--num_prompts", type=int, default=None,
                        help="Limit to the first N prompts after the split (smoke-test screen)")
    parser.add_argument("--num_samples", type=int, default=NUM_SAMPLES,
                        help="Number of samples (== distinct styles) per prompt")
    parser.add_argument("--num_workers", type=int, default=DEFAULT_NUM_WORKERS,
                        help="Number of concurrent API workers (threads)")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE})")
    parser.add_argument("--top_p", type=float, default=DEFAULT_TOP_P,
                        help=f"Top-p sampling parameter (default: {DEFAULT_TOP_P})")
    parser.add_argument("--top_k", type=int, default=DEFAULT_TOP_K,
                        help=f"Top-k sampling parameter (default: {DEFAULT_TOP_K})")
    parser.add_argument("--output_folder", type=str, default=None,
                        help=f"Output folder name under {HISTORY_DIR}")
    parser.add_argument("--skip_eval", action="store_true",
                        help="Skip the final evaluation pass.")
    parser.add_argument("--split", type=str, choices=["all", "val", "test"], default="test",
                        help="Which subset of prompts to run (val=10%%, test=90%%, all=100%%)")
    parser.add_argument("--val_repeat", type=int, default=DEFAULT_VAL_REPEAT,
                        help=f"Val replication factor (default: {DEFAULT_VAL_REPEAT})")
    parser.add_argument("--style_pool_limit", type=int, default=STYLE_POOL_LIMIT,
                        help="Use only the first N styles of the pre-generated pool, so promptplus / pselect / "
                             "explore_preprocess / explore_training condition on the SAME style subset "
                             f"(default: {STYLE_POOL_LIMIT}; pass 0 for the whole pool).")
    parser.add_argument("--reuse_seed_pool", action="store_true",
                        help="Ablation: draw concepts from the frozen offline pool.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_folder = args.output_folder
    run_exploration(
        num_samples=args.num_samples, num_workers=args.num_workers,
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        output_folder=output_folder, split=args.split,
        val_repeat=args.val_repeat, reuse_seed_pool=args.reuse_seed_pool, skip_eval=args.skip_eval,
        style_pool_limit=args.style_pool_limit,
        model=args.model, judge_model=args.judge_model, num_prompts=args.num_prompts)
