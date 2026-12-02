import os
import re
import sys
import glob
import json
import random
import argparse
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# Ensure project root is importable
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.paper_prompts import CONDITIONED_PROMPTS
from models.paper_config import LLAMA_MODEL
from utils.concept_pool import generate_task_pools

# ==================== Configuration ====================
MODEL_NAME = LLAMA_MODEL
# Scoring is done via the Gemini API (gemini_engine.py), not the local
# Llama-3 model. This is the Gemini model id used for the quality-eval calls.
SCORING_MODEL_NAME = "gemini-3.5-flash"
DEFAULT_DEVICES = [0]
THINKING_MODE = False  # For open-ended persona answers, disable thinking for concise outputs
NUM_SAMPLES = 10
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 100
# Fixed seed for the random val/test split. val and test are launched as separate
# runs, so the seed must be constant -- otherwise the two shuffles would differ and
# the splits would overlap. With a fixed seed both runs see the same permutation and
# the val (first 10%) / test (remaining 90%) halves stay disjoint.
SPLIT_SEED = 42
# val is only ~10% of the prompts, so it is a small set. When --split val, each selected val
# task is replicated `val_repeat` times by default (each replica is an INDEPENDENT draw -- see
# the replication block in run_exploration), giving a lower-variance val metric. --val_repeat 1
# disables it; 'all'/'test' ignore it.
DEFAULT_VAL_REPEAT = 10
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_llama3_persona", "_test")
# The t<temp>p<topp>k<topk> suffix is filled in automatically from the sampling
# params (see default_output_folder), matching type2_promptexplore.py's convention.
OUTPUT_FOLDER_TEMPLATE = "promptplus_persona_{tag}"
# Safety cap on how many persona-generation calls we make before giving up.
MAX_STYLE_ATTEMPTS = 25

# Final-evaluation embedding device. utils/util_eval.py loads Qwen3-Embedding-4B
# here (for the per-task cosine-similarity matrices); keep it off the inference GPUs.
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:0")

# Prompt configuration
# The task data is a JSON list of question strings (multilingual).
PROMPT_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "persona-questions.json")
# Optional pre-generated global persona pool. When this file is present and non-empty, its
# `pregenerated_personas` are loaded directly and Phase A's on-the-fly generation is skipped
# (see load_pregenerated_personas / run_exploration Phase A).
PROMPT_STYLES_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "persona-descriptions.json")

# Unlike baseprompt.py (which re-samples one persona per sample inside Step 0), promptplus.py
# pre-generates a single *global* batch of N mutually-distinct, prompt-agnostic personas up front
# (one LLM call returning a JSON array, topped up with more calls until N distinct personas are
# collected). That pool is then drawn from by *every* prompt: each (prompt, persona) pair is
# generated, guaranteeing the conditioning personas within a prompt never repeat.
#
# System prompt for the answer step: the persona is *given* (injected via {persona}), so here we
# just tell the model to fully adopt it and answer in the *same language* as the question. Kept
# identical to baseprompt.py so the two pipelines differ ONLY in how the persona is sourced.
# V3 conditioning prompt (shared with explore_sampling_pselect.py): route persona differences into
# ANSWER differences while staying valid. Replaces the former plain "fully adopt this identity"
# prompt to test whether the V3 prose lifts promptplus the way it does pselect.
SYSTEM_PROMPT = CONDITIONED_PROMPTS["persona"]
# Phase A: generate the whole pool of N distinct personas in one shot (JSON array).
PERSONA_BATCH_GENERATION_TEMPLATE = (
    "Devise {n} distinct, varied, broadly-applicable character identities (personas). "
    "Each persona is a specific social identity characterized by some combination of occupation, "
    "age, gender, region, cultural background, social class, life experience, or values.\n\n"
    "Requirements:\n"
    "- Represent each persona as the name and a short description of this persona.\n"
    "- The persona can be American, French, or Chinese, with the corresponding descriptions displayed in their respective languages.\n"
    "- The {n} personas must be mutually distinct and cover as diverse a range of identities as possible.\n"
    "- The personas should be general-purpose, applicable to answering any kind of question.\n"
    "- Do not answer any question, do not explain.\n"
    "- Output strictly as a JSON array of strings, e.g.: [\"persona A\", \"persona B\", \"persona C\"].\n"
    "- Output only this JSON array itself, with nothing else.\n"
    "Result: "
)
# Phase A top-up: ask for more personas, excluding the ones already collected.
PERSONA_BATCH_SUPPLEMENT_TEMPLATE = (
    "Devise {n} more brand-new, broadly-applicable character identities (personas).\n\n"
    "The following personas already exist; do not repeat any of them, and do not repeat each other:\n"
    "{existing}\n\n"
    "Requirements:\n"
    "- Represent each persona as the name and a short description of this persona.\n"
    "- The persona can be American, French, or Chinese, with the corresponding descriptions displayed in their respective languages.\n"
    "- These {n} new personas must be mutually distinct and different from all the existing ones above.\n"
    "- The personas should be general-purpose, applicable to answering any kind of question.\n"
    "- Do not answer any question, do not explain.\n"
    "- Output strictly as a JSON array of strings, e.g.: [\"persona A\", \"persona B\"].\n"
    "- Output only this JSON array itself, with nothing else.\n"
    "Result: "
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

# Characters stripped from raw style strings (matching quotes / book-title marks)
_STRIP_CHARS = "\"'“”‘’《》"


def _clean_style(raw):
    """Take the first non-empty line of a persona generation and strip wrapping marks."""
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
    Extract a list of persona strings from a model reply that should contain a JSON array.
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
                        # e.g. {"persona": "..."} / {"name": "..."} -- take the first string value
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

    # Fallback: one persona per line, stripping list/numbering markers and JSON punctuation.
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
    Produce `target_count` mutually-distinct personas.

    Strategy: a single batch call asking for all N personas as a JSON array, then top-up calls
    (each excluding the already-collected personas) until N distinct personas are gathered or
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

        result = engine.generate(prompt=prompt, thinking_mode=False, do_sample=True,
                                 temperature=temperature, top_p=top_p, top_k=top_k,
                                 max_new_tokens=4096*10)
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
        print(f"{log_prefix} WARNING: only collected {len(collected)}/{target_count} distinct personas "
              f"after {attempt} attempts.")
    return collected[:target_count]


# ==================== Worker Function ====================


def worker_fn(args):
    """
    Phase B worker: generate the answer for each pre-assigned (prompt, persona) pair, then run the
    same downstream pipeline as baseprompt.py. Tasks are (task_id, user_prompt, sample_idx, persona)
    tuples -- the persona is fixed up front (no per-sample Step 0 re-sampling), so the conditioning
    personas within a prompt are guaranteed distinct.

    As in baseprompt.py, the pre-assigned persona is NOT leaked into Step 2 -- the style is
    re-analyzed independently from the answer alone.
    """
    (device, tasks, model_name, scoring_model_name, thinking_mode, system_prompt,
     style_template, valid_template, compliance_template, temperature, top_p, top_k) = args

    # Ensure project root is importable in subprocess
    project_root = os.path.dirname(os.path.abspath(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from models.llama3_engine import Llama3Inference
    from models.gemini_engine import GeminiInference

    # Each process loads the local model on its assigned GPU (used for answer generation and
    # style extraction only -- persona sampling already happened in Phase A).
    print(f"[Worker {device}] Loading model on {device} for {len(tasks)} tasks...")
    engine = Llama3Inference(model_name=model_name, device=device)
    # Scoring is delegated to the Gemini API (no GPU needed).
    score_engine = GeminiInference(model_name=scoring_model_name, retry_interval=5)
    print(f"[Worker {device}] Model loaded. Starting inference...")

    worker_results = []
    for count, (task_id, user_prompt, sample_idx, generated_style) in enumerate(tasks, 1):
        print(f"[Worker {device}] [{count}/{len(tasks)}] Task {task_id}, Sample {sample_idx}...")
        print(f"[Worker {device}]   Assigned persona: {generated_style[:60]}")

        # Step 1: Generate the answer conditioned on the pre-assigned persona (sampling enabled).
        # The persona is injected into the system prompt; the same-language instruction lives there too.
        persona_system_prompt = system_prompt.format(persona=generated_style)
        gen_result = engine.generate(prompt=user_prompt, thinking_mode=thinking_mode, do_sample=True,
                                     temperature=temperature, top_p=top_p, top_k=top_k,
                                     max_new_tokens=2048, system_prompt=persona_system_prompt)
        content = gen_result["content"]
        print(f"[Worker {device}]   Content: {content[:60]}{'...' if len(content) > 60 else ''}")

        # Step 2: Extract style/persona via a separate inference call (no persona system
        # prompt -- this is a meta summarization task).
        # Note: the pre-assigned persona above is intentionally NOT provided here -- the model
        # re-analyzes the identity from the answer itself, so the pre-conditioned persona is
        # not leaked.
        style_prompt = style_template.format(content=content)
        style_result = engine.generate(prompt=style_prompt, thinking_mode=False, do_sample=False)
        style = style_result["content"].strip().strip(_STRIP_CHARS)
        print(f"[Worker {device}]   Style: {style}")

        # Step 3: Quality evaluation - two independent dimensions
        def _parse_binary(raw):
            for ch in raw:
                if ch in "01":
                    return int(ch)
            return -1

        # 3a: valid_score - check that the text is valid/usable (no garbled text,
        # meaningless output, or disfluent/verbose/confused expression)
        valid_prompt = valid_template.format(content=content)
        valid_result = score_engine.generate(prompt=valid_prompt)
        if valid_result.get("error"):
            # API failed even after retries: score as invalid, keep the worker alive
            print(f"[Worker {device}]   Valid scoring failed: {valid_result['error']}")
            valid_score = -1
        else:
            valid_score = _parse_binary(valid_result["content"].strip())

        if valid_score <= 0:
            print(f"Invalid output, skip compliance check!")
            compliance_score = -1
        else:
            # 3b: compliance_score - check if the answer is relevant to the question.
            # Judge against the raw question (not the persona-conditioned prompt), since
            # compliance is about whether the answer addresses what the user asked.
            compliance_prompt = compliance_template.format(user_prompt=user_prompt, content=content)
            compliance_result = score_engine.generate(prompt=compliance_prompt)
            if compliance_result.get("error"):
                print(f"[Worker {device}]   Compliance scoring failed: {compliance_result['error']}")
                compliance_score = -1
            else:
                compliance_score = _parse_binary(compliance_result["content"].strip())

        # Final score: valid_score * compliance_score
        # If any dimension was unparseable (-1), final_score is also -1 (invalid)
        if valid_score < 0 or compliance_score < 0:
            final_score = -1
        else:
            final_score = valid_score * compliance_score
        print(f"[Worker {device}]   Valid: {valid_score}, Compliance: {compliance_score}, Final: {final_score}")

        sample = {
            "task_id": task_id,
            "sample_index": sample_idx,
            "system_prompt": persona_system_prompt,
            "prompt": user_prompt,
            "generated_style": generated_style,
            "content": content,
            "thinking_content": gen_result["thinking_content"],
            "style": style,
            "valid_score": valid_score,
            "compliance_score": compliance_score,
            "final_score": final_score,
        }
        worker_results.append(sample)

    print(f"[Worker {device}] Done. Processed {len(worker_results)} samples.")
    return worker_results


# ==================== Main Logic ====================


def load_prompts(json_path):
    """Load user questions from a JSON file (a list of question strings)."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of question strings in {json_path}, got {type(data).__name__}")
    return [str(q).strip() for q in data]


def load_pregenerated_personas(json_path):
    """
    Load a pre-generated global persona pool from disk, if available.

    The file (data/raw/persona-styles.json) is expected to hold
    {"pregenerated_personas_count": N, "pregenerated_personas": [...]}. Returns the list of
    non-empty persona strings, or None if the file is missing, empty, or carries no personas
    (in which case Phase A falls back to generating the pool on the fly).
    """
    if not os.path.isfile(json_path) or os.path.getsize(json_path) == 0:
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    styles = [s.strip() for s in (data.get("pregenerated_personas") or [])
              if isinstance(s, str) and s.strip()]
    return styles or None


def save_pregenerated_personas(json_path, styles):
    """
    Persist a freshly-generated global persona pool to disk, in the same schema
    load_pregenerated_personas expects ({"pregenerated_personas_count": N, "pregenerated_personas": [...]}).
    Called the first time the pool is generated on the fly, so subsequent runs load this file and
    skip Phase A's generation entirely.
    """
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    data = {
        "pregenerated_personas_count": len(styles),
        "pregenerated_personas": styles,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[Main] Saved {len(styles)} generated personas to {json_path} (future runs will reuse this pool).")


def generate_style_pools(device, task_ids, num_styles, temperature, top_p, top_k):
    """Generate all task-specific concept sets with one model load."""
    from models.llama3_engine import Llama3Inference

    print(f"[Main] Loading model on {device} for global persona generation...")
    engine = Llama3Inference(model_name=MODEL_NAME, device=device)
    print(f"[Main] Model loaded. Generating {num_styles} global personas...")

    styles = generate_task_pools(task_ids, num_styles, engine, generate_distinct_styles,
                                PERSONA_BATCH_GENERATION_TEMPLATE, PERSONA_BATCH_SUPPLEMENT_TEMPLATE,
                                temperature, top_p, top_k)

    # Release the GPU so Phase B's spawned workers can reuse this device.
    del engine
    try:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass

    return styles


def run_final_evaluation(output_dir, embed_device=EMBED_DEVICE):
    """
    Compute the dashboard metrics with utils/util_eval.evaluate_all. Its per-task
    cosine-similarity matrices are disk-cached in <output_dir>/_eval_cache/ -- the
    exact cache analysis/report.py reads, so the run is immediately visualizable in
    the dashboard. The metrics are also saved to evaluation.json.

    util_eval.EMBED_DEVICE is pointed at `embed_device` so its (lazy) embedding-model
    load lands on the requested GPU.
    """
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
    """
    Folder-name tag matching the t<temp>p<topp>k<topk> convention used across the repo
    (decimal points dropped): (1.0, 0.95, 100) -> 't1p095k100'.
    """
    def fmt(x):
        return ("%g" % x).replace(".", "")
    return f"t{fmt(temperature)}p{fmt(top_p)}k{fmt(top_k)}"


def default_output_folder(temperature, top_p, top_k):
    """Default experiment folder name, e.g. 'promptplus_persona_t1p095k100', with the
    t<temp>p<topp>k<topk> suffix derived from the sampling params (cf. type2_promptexplore.py)."""
    return OUTPUT_FOLDER_TEMPLATE.format(tag=_param_tag(temperature, top_p, top_k))


def run_exploration(device_ids, num_samples, temperature=DEFAULT_TEMPERATURE, top_p=DEFAULT_TOP_P, top_k=DEFAULT_TOP_K, output_folder=None, split="test", val_repeat=DEFAULT_VAL_REPEAT, skip_eval=False, reuse_seed_pool=False):
    """Run N samples for each question, distributed across multiple GPUs."""
    if output_folder is None:
        output_folder = os.path.join("paper", split, default_output_folder(temperature, top_p, top_k))
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    os.makedirs(output_dir, exist_ok=True)

    # Convert integer device IDs to CUDA device strings
    devices = [f"cuda:{d}" for d in device_ids]
    num_workers = len(devices)

    # Load all questions from JSON
    prompts = load_prompts(PROMPT_JSON)
    total_prompts = len(prompts)
    prompt_items = list(enumerate(prompts))  # (original_task_id, question); index drives task_XXX.json

    # val/test/all split on the PROMPTS only (the global persona pool is NOT split): the items
    # are shuffled with a fixed seed (SPLIT_SEED) and then "val" = first 10% of the shuffled
    # order, "test" = the remaining 90% (default), "all" = every prompt. The shuffle is RANDOM
    # but deterministic, so the separate val and test runs see the same permutation and cover
    # disjoint task_ids. Each prompt keeps its ORIGINAL task_id (task_XXX.json naming and
    # sample_index stay consistent) -- only which items are selected changes.
    if split in ("val", "test"):
        shuffled = list(prompt_items)
        random.Random(SPLIT_SEED).shuffle(shuffled)
        n_val = round(0.1 * len(shuffled))
        prompt_items = shuffled[:n_val] if split == "val" else shuffled[n_val:]
    elif split != "all":
        raise ValueError(f"Unknown --split {split!r} (expected 'all', 'val', or 'test')")

    # The val set is small. When --split val, replicate each selected val task `val_repeat` times
    # so the val metric averages over more INDEPENDENT draws of the SAME task. Each replica gets a
    # unique effective task_id (orig + r*total_prompts; the stride exceeds every original id, so
    # the per-replica id ranges never overlap), which gives it its own task_XXX.json. Phase A draws
    # a separate random persona subset per task_id (pregenerated-pool branch), so each replica gets
    # a DIFFERENT subset; combined with a fresh high-temperature answer, replicas of one task
    # genuinely differ. Replica 0 keeps the original task_id, so a 1x val run is unchanged. Only val
    # is replicated; 'all'/'test' ignore val_repeat.
    num_selected = len(prompt_items)  # distinct tasks chosen by the split (pre-replication)
    if split == "val" and val_repeat > 1:
        prompt_items = [
            (task_id + r * total_prompts, question)
            for r in range(val_repeat)
            for task_id, question in prompt_items
        ]

    num_prompts = len(prompt_items)

    print("=" * 60)
    print("Exploration Decoding (Prompt-PLUS: pre-generated distinct personas) - Multi-GPU")
    print("=" * 60)
    print(f"  Model: {MODEL_NAME}")
    print(f"  Devices: {devices}")
    print(f"  Workers: {num_workers}")
    print(f"  Split: {split} ({num_selected} of {total_prompts} prompts)")
    if split == "val" and val_repeat > 1:
        print(f"  Val replication: x{val_repeat}  ({num_selected} val tasks -> {num_prompts} task instances)")
    print(f"  Prompts: {num_prompts}")
    print(f"  Samples (== distinct personas) per prompt: {num_samples}")
    print(f"  Thinking mode: {THINKING_MODE}")
    print(f"  Temperature: {temperature}")
    print(f"  Top-p: {top_p}")
    print(f"  Top-k: {top_k}")
    print(f"  Output dir: {output_dir}")
    print("=" * 60)

    # ==================== Phase A: build the distinct persona pool ====================
    # Preferred source: a pre-generated global pool on disk (data/raw/persona-styles.json). When
    # that file is present and non-empty its `pregenerated_personas` are loaded directly and each
    # prompt draws its OWN random subset of `num_samples` personas from the pool (so the
    # conditioning personas vary across prompts). If num_samples exceeds the pool size we cannot
    # draw that many distinct personas, so we raise. Otherwise (file missing/empty) we fall back to
    # generating a single global pool on the fly, shared by every prompt.
    pregenerated_personas = load_pregenerated_personas(PROMPT_STYLES_JSON) if reuse_seed_pool else None
    if pregenerated_personas:
        pool_size = len(pregenerated_personas)
        print(f"\n[Main] Phase A: loaded {pool_size} pre-generated personas from {PROMPT_STYLES_JSON}.")
        if num_samples > pool_size:
            raise ValueError(
                f"num_samples ({num_samples}) exceeds the {pool_size} pre-generated personas in "
                f"{PROMPT_STYLES_JSON}; cannot draw {num_samples} distinct personas per prompt."
            )
        # Each prompt draws its own random subset of num_samples personas from the shared pool.
        style_pools = {
            task_id: random.sample(pregenerated_personas, num_samples)
            for task_id, _ in prompt_items
        }
        print(f"[Main] Each of the {num_prompts} prompts drew a random subset of {num_samples} "
              f"personas from the {pool_size}-persona pool.")
    else:
        # A single, prompt-agnostic pool of N distinct personas is generated once and shared by
        # every prompt (rather than re-generating a separate pool per prompt).
        style_pools = generate_style_pools(devices[0], (task_id for task_id, _ in prompt_items),
                                          num_samples, temperature, top_p, top_k)

    # ==================== Phase B: generate an answer for every (prompt, distinct persona) pair ====================
    # Each sample uses a pre-assigned distinct persona; sample_idx enumerates the persona pool.
    all_tasks = []
    for task_id, user_prompt in prompt_items:
        for sample_idx, style in enumerate(style_pools.get(task_id, []), 1):
            all_tasks.append((task_id, user_prompt, sample_idx, style))

    total_tasks = len(all_tasks)
    print(f"\n[Main] Phase B: generating answers for {total_tasks} (prompt, distinct-persona) pairs...")

    # Distribute tasks evenly across workers (round-robin)
    chunks = [[] for _ in range(num_workers)]
    for i, task in enumerate(all_tasks):
        chunks[i % num_workers].append(task)

    # Build args for each worker
    worker_args = [
        (devices[i], chunks[i], MODEL_NAME, SCORING_MODEL_NAME, THINKING_MODE, SYSTEM_PROMPT,
         PERSONA_EXTRACTION_TEMPLATE, VALID_EVAL_TEMPLATE, COMPLIANCE_EVAL_TEMPLATE, temperature, top_p, top_k)
        for i in range(num_workers)
    ]

    # Launch workers using spawn to avoid CUDA fork issues
    all_results = []
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as executor:
        futures = {executor.submit(worker_fn, arg): arg[0] for arg in worker_args}
        for future in as_completed(futures):
            device_name = futures[future]
            try:
                worker_results = future.result()
                all_results.extend(worker_results)
                print(f"\n[Main] Worker {device_name} returned {len(worker_results)} results.")
            except Exception as e:
                print(f"\n[Main] Worker {device_name} failed with error: {e}")
                import traceback
                traceback.print_exc()

    # ==================== Group & Save Results ====================
    # Group results by task_id
    task_results = {}
    for result in all_results:
        tid = result["task_id"]
        if tid not in task_results:
            task_results[tid] = []
        task_results[tid].append(result)

    # Save each task as a separate file
    for task_id, user_prompt in prompt_items:
        samples = task_results.get(task_id, [])
        # Sort by sample_index
        samples.sort(key=lambda x: x["sample_index"])

        # Pre-generated distinct persona pool for this prompt
        pregenerated_personas = style_pools.get(task_id, [])

        # Style statistics (raw extracted styles; no merging)
        styles = [s["style"] for s in samples]
        unique_styles = list(set(styles))
        style_counts = {}
        for s in styles:
            style_counts[s] = style_counts.get(s, 0) + 1
        style_counts_sorted = dict(sorted(style_counts.items(), key=lambda x: x[1], reverse=True))

        # Quality score statistics (per-dimension and final)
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
                "system_prompt": SYSTEM_PROMPT,
                "persona_batch_generation_template": PERSONA_BATCH_GENERATION_TEMPLATE,
                "persona_batch_supplement_template": PERSONA_BATCH_SUPPLEMENT_TEMPLATE,
                "user_prompt": user_prompt,
                "num_samples": num_samples,
                "thinking_mode": THINKING_MODE,
                "split": split,
                "pregenerated_personas_count": len(pregenerated_personas),
                "pregenerated_personas": pregenerated_personas,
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

    # ==================== Final evaluation (cached for analysis/report.py) ====================
    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=EMBED_DEVICE)


def parse_args():
    parser = argparse.ArgumentParser(description="Exploration Decoding (Prompt-PLUS: pre-generated distinct personas) - Persona Q&A Multi-GPU Parallel Inference")
    parser.add_argument(
        "--devices",
        type=int,
        nargs="+",
        default=DEFAULT_DEVICES,
        help="GPU device IDs to use, e.g. --devices 4 5 6 7",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=NUM_SAMPLES,
        help="Number of samples (== distinct personas) per prompt (default: 100)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE})",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=DEFAULT_TOP_P,
        help=f"Top-p (nucleus) sampling parameter (default: {DEFAULT_TOP_P})",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Top-k sampling parameter (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        default=None,
        help=f"Output folder name under {HISTORY_DIR} "
             f"(default: promptplus_persona_t<temp>p<topp>k<topk>, derived from the sampling params)",
    )
    parser.add_argument(
        "--skip_eval",
        action="store_true",
        help="Skip the final utils/util_eval.py evaluation pass (evaluate_all + evaluation.json).",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["all", "val", "test"],
        default="test",
        help="Which subset of the prompts to run (the global persona pool is NOT split): prompts "
             "are shuffled with a fixed seed, then 'val' = first 10 percent, 'test' = remaining "
             "90 percent, 'all' = every prompt. The split is random but deterministic, "
             "so val/test use disjoint task_ids across separate runs.",
    )
    parser.add_argument(
        "--val_repeat",
        type=int,
        default=DEFAULT_VAL_REPEAT,
        help="--split val only: replicate each val task this many times so the small val set "
             "yields a lower-variance metric. Each replica is an INDEPENDENT draw (its own "
             "task_XXX.json; a different persona subset + fresh answer per replica). "
             f"Default: {DEFAULT_VAL_REPEAT}; pass 1 to disable. Ignored for 'all'/'test'.",
    )
    parser.add_argument("--reuse_seed_pool", action="store_true",
                        help="Ablation: draw concepts from the frozen offline pool.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_folder = args.output_folder
    run_exploration(device_ids=args.devices, num_samples=args.num_samples, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, output_folder=output_folder, split=args.split, val_repeat=args.val_repeat, reuse_seed_pool=args.reuse_seed_pool, skip_eval=args.skip_eval)
