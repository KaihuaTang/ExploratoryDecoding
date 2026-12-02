import os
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

# ==================== Configuration ====================
MODEL_NAME = "/home/kaihua/checkpoints/Qwen3-8B"
# Scoring is done via the Gemini API (gemini_engine.py), not the local
# Qwen3 model. This is the Gemini model id used for the quality-eval calls.
SCORING_MODEL_NAME = "gemini-3.1-flash-lite"
DEFAULT_DEVICES = [0, 1, 2, 3]
THINKING_MODE = False  # For open-ended persona answers, disable thinking for concise outputs
NUM_SAMPLES = 10
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 100
# Single fixed RNG seed shared by both random procedures: (1) the val/test split shuffle and
# (2) Phase A's per-prompt persona draw. val and test are launched as separate runs, so the seed
# must be constant -- with a fixed seed both runs see the same permutation (the val=first 10% /
# test=remaining 90% halves stay disjoint) AND each task_id always draws the same persona subset
# (Phase A seeds a per-task RNG with RANDOM_SEED + task_id, so the subset depends only on task_id,
# not on the split or iteration order).
RANDOM_SEED = 42
# val is only ~10% of the prompts, so it is a small set. When --split val, each selected val
# task is replicated `val_repeat` times by default (each replica is an INDEPENDENT draw -- see
# the replication block in run_exploration), giving a lower-variance val metric. --val_repeat 1
# disables it; 'all'/'test' ignore it.
DEFAULT_VAL_REPEAT = 10
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_qwen3_persona", "_test")
# The t<temp>p<topp>k<topk> suffix is filled in automatically from the sampling
# params (see default_output_folder), matching type2_promptexplore.py's convention.
OUTPUT_FOLDER_TEMPLATE = "promptplus_gt_persona_{tag}"

# Final-evaluation embedding device. utils/util_eval.py loads Qwen3-Embedding-4B
# here (for the per-task cosine-similarity matrices); keep it off the inference GPUs.
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:7")

# Prompt configuration
# The task data is a JSON list of question strings (multilingual).
PROMPT_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "persona-questions.json")
# Persona pool source: the interview corpus. The file is a JSON list of persona records; each
# record's `description` field is one persona. Phase A draws a random subset of these
# descriptions per prompt (see load_persona_descriptions / run_exploration Phase A).
PERSONA_INTERVIEW_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "persona-interview.json")

# Unlike baseprompt.py (which re-samples one persona per sample inside Step 0), promptplus.py
# draws its personas up front from the interview corpus (data/raw/persona-interview.json): each
# prompt gets a random subset of `num_samples` real persona descriptions, so the conditioning
# personas within a prompt are guaranteed distinct.
#
# System prompt for the answer step: the persona is *given* (injected via {persona}), so here we
# just tell the model to fully adopt it and answer in the *same language* as the question. Kept
# identical to baseprompt.py so the two pipelines differ ONLY in how the persona is sourced.
SYSTEM_PROMPT_PLAIN = (
    "You will role-play the following a character: {persona}\n\n"
    "Fully adopt that identity's perspective, tone, and stance to answer the user's question.\n\n"
    "Requirements:\n"
    "1. You must answer in the same language as the user's question (whatever language the "
    "question is in, answer in that same language);\n"
    "2. Directly give the answer from that identity's perspective; do not state or explain "
    "what identity you are playing."
)
# The V3 conditioning prose shared by baseprompt/promptplus/pselect. --template v3 makes the
# oracle TEMPLATE-MATCHED to the compared methods (Appendix A "matched oracle" item); the
# default stays the historical plain prose so existing runs remain reproducible.
SYSTEM_PROMPT_V3 = (
    "You will role-play the following character: {persona}\n\n"
    "Answer the user's question entirely from inside this person's head -- their perspective, "
    "priorities, values, and way of talking.\n\n"
    "To stay true to this person:\n"
    "- Lead with what THIS person cares about most. Surface the angle, concern, or example they "
    "would raise that a generic answer would miss; skip the obvious points everyone already makes.\n"
    "- Commit to one clear stance and follow it through. Do not hedge into a neutral, cover-all-sides "
    "summary -- say what this person actually believes, even though others would disagree.\n"
    "- Ground the answer in concrete specifics from this person's world (their experience, examples, "
    "references), not abstract generalities.\n"
    "- Let the shape of the answer fit the person: some are blunt and brief, some tell a story, some "
    "reason step by step, some give a sharp verdict. Match this person.\n\n"
    "Requirements:\n"
    "1. Answer in the same language as the user's question;\n"
    "2. Give a direct, coherent, on-topic answer that genuinely addresses the question; do not state "
    "or explain which identity you are playing;\n"
    "3. Keep it a real answer to the question -- opinionated and specific, never off-topic, garbled, "
    "or contrarian just to be different."
)
SYSTEM_PROMPT = SYSTEM_PROMPT_PLAIN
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
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from models.qwen3_engine import Qwen3Inference
    from models.gemini_engine import GeminiInference

    # Each process loads the local model on its assigned GPU (used for answer generation and
    # style extraction only -- persona sampling already happened in Phase A).
    print(f"[Worker {device}] Loading model on {device} for {len(tasks)} tasks...")
    engine = Qwen3Inference(model_name=model_name, device=device)
    # Scoring is delegated to the Gemini API (no GPU needed).
    score_engine = GeminiInference(model_name=scoring_model_name)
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


def load_persona_descriptions(json_path):
    """
    Load the persona pool from the interview corpus (data/raw/persona-interview.json).

    The file is a JSON list of persona records; each record's `description` field is one persona.
    Returns the list of non-empty description strings (the candidate personas Phase A samples from).
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(
            f"Expected a JSON list of persona records in {json_path}, got {type(data).__name__}")
    descriptions = [str(p.get("description", "")).strip() for p in data if isinstance(p, dict)]
    descriptions = [d for d in descriptions if d]
    if not descriptions:
        raise ValueError(f"No non-empty persona descriptions found in {json_path}.")
    return descriptions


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


def run_exploration(device_ids, num_samples, temperature=0.6, top_p=0.95, top_k=20, output_folder=None, split="all", val_repeat=DEFAULT_VAL_REPEAT, skip_eval=False):
    """Run N samples for each question, distributed across multiple GPUs."""
    if output_folder is None:
        output_folder = default_output_folder(temperature, top_p, top_k)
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
    # are shuffled with a fixed seed (RANDOM_SEED) and then "val" = first 10% of the shuffled
    # order, "test" = the remaining 90%, "all" = every prompt (default). The shuffle is RANDOM
    # but deterministic, so the separate val and test runs see the same permutation and cover
    # disjoint task_ids. Each prompt keeps its ORIGINAL task_id (task_XXX.json naming and
    # sample_index stay consistent) -- only which items are selected changes.
    if split in ("val", "test"):
        shuffled = list(prompt_items)
        random.Random(RANDOM_SEED).shuffle(shuffled)
        n_val = round(0.1 * len(shuffled))
        prompt_items = shuffled[:n_val] if split == "val" else shuffled[n_val:]
    elif split != "all":
        raise ValueError(f"Unknown --split {split!r} (expected 'all', 'val', or 'test')")

    # The val set is small. When --split val, replicate each selected val task `val_repeat` times
    # so the val metric averages over more INDEPENDENT draws of the SAME task. Each replica gets a
    # unique effective task_id (orig + r*total_prompts; the stride exceeds every original id, so
    # the per-replica id ranges never overlap), which gives it its own task_XXX.json AND -- because
    # Phase A seeds the per-task persona draw with RANDOM_SEED + task_id -- a DIFFERENT persona
    # subset per replica (plus a fresh high-temperature answer). So replicas of one task genuinely
    # differ. Replica 0 keeps the original task_id, so a 1x val run is unchanged. Only val is
    # replicated; 'all'/'test' ignore val_repeat.
    num_selected = len(prompt_items)  # distinct tasks chosen by the split (pre-replication)
    if split == "val" and val_repeat > 1:
        prompt_items = [
            (task_id + r * total_prompts, question)
            for r in range(val_repeat)
            for task_id, question in prompt_items
        ]

    num_prompts = len(prompt_items)

    print("=" * 60)
    print("Exploration Decoding (Prompt-PLUS: personas from the interview corpus) - Multi-GPU")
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

    # ==================== Phase A: draw the persona pool from the interview corpus ====================
    # Personas are no longer generated: every persona is the `description` of a real persona in
    # data/raw/persona-interview.json. Each prompt draws its OWN random subset of `num_samples`
    # descriptions from the full corpus (so the conditioning personas vary across prompts and stay
    # distinct within a prompt). If num_samples exceeds the corpus size we cannot draw that many
    # distinct personas, so we raise.
    persona_pool = load_persona_descriptions(PERSONA_INTERVIEW_JSON)
    pool_size = len(persona_pool)
    print(f"\n[Main] Phase A: loaded {pool_size} persona descriptions from {PERSONA_INTERVIEW_JSON}.")
    if num_samples > pool_size:
        raise ValueError(
            f"num_samples ({num_samples}) exceeds the {pool_size} persona descriptions in "
            f"{PERSONA_INTERVIEW_JSON}; cannot draw {num_samples} distinct personas per prompt."
        )
    # Each prompt draws its own random subset of num_samples persona descriptions from the corpus,
    # using a per-task RNG (RANDOM_SEED + task_id) so the draw is reproducible across reruns and
    # depends only on task_id (not on the split or iteration order).
    style_pools = {
        task_id: random.Random(RANDOM_SEED + task_id).sample(persona_pool, num_samples)
        for task_id, _ in prompt_items
    }
    print(f"[Main] Each of the {num_prompts} prompts drew a random subset of {num_samples} "
          f"persona descriptions from the {pool_size}-description corpus.")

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

        # The persona descriptions (drawn from the interview corpus) used for this prompt
        task_personas = style_pools.get(task_id, [])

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
                "persona_source": PERSONA_INTERVIEW_JSON,
                "user_prompt": user_prompt,
                "num_samples": num_samples,
                "thinking_mode": THINKING_MODE,
                "split": split,
                "personas_count": len(task_personas),
                "personas": task_personas,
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
    print("\nPer-task style counts (personas / raw):")
    print("-" * 40)
    for task_id, user_prompt in prompt_items:
        samples = task_results.get(task_id, [])
        persona_count = len(style_pools.get(task_id, []))
        style_count = len(set(s["style"] for s in samples))
        f_scores = [s["final_score"] for s in samples]
        f_dist = f"F0={f_scores.count(0)} F1={f_scores.count(1)}"
        print(f"  Task {task_id:03d} ({len(samples)} samples, {persona_count} personas / {style_count} raw styles, {f_dist}): "
              f"{user_prompt[:40]}...")
    print("=" * 60)

    # ==================== Final evaluation (cached for analysis/report.py) ====================
    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=EMBED_DEVICE)


def parse_args():
    parser = argparse.ArgumentParser(description="Exploration Decoding (Prompt-PLUS: personas from the interview corpus) - Persona Q&A Multi-GPU Parallel Inference")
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
        default="all",
        help="Which subset of the prompts to run (the global persona pool is NOT split): prompts "
             "are shuffled with a fixed seed, then 'val' = first 10 percent, 'test' = remaining "
             "90 percent, 'all' = every prompt (default). The split is random but deterministic, "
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
    parser.add_argument(
        "--template",
        type=str,
        choices=["plain", "v3"],
        default="plain",
        help="Conditioning system prompt: 'plain' = historical oracle prose (default, matches "
             "existing runs); 'v3' = the shared V3 prose used by baseprompt/promptplus/pselect "
             "(the template-MATCHED oracle of Appendix A).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.template == "v3":
        SYSTEM_PROMPT = SYSTEM_PROMPT_V3
    output_folder = args.output_folder or default_output_folder(args.temperature, args.top_p, args.top_k)
    run_exploration(device_ids=args.devices, num_samples=args.num_samples, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, output_folder=output_folder, split=args.split, val_repeat=args.val_repeat, skip_eval=args.skip_eval)
