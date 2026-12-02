"""
Verbalized Sampling (VS-Standard, Zhang et al. 2025) for the persona Q&A task,
local Qwen3-8B backbone (paper Appendix A item 5).

Instead of the baseline's N independent high-temperature generate calls per task,
each task instance issues ONE packed call: the system prompt instructs the model
to verbalize a set of {k}=num_samples responses, each wrapped in
<response><text>...</text><probability>...</probability></response> tags, sampled
from its full answer distribution. The blocks are parsed (robustly: missing
probability tolerated, truncated final block tolerated); if fewer than
num_samples texts come back, up to 3 top-up calls with the same prompt are issued
and the first num_samples parsed texts are kept (never crashes on a short pool --
whatever exists is recorded). The verbalized probability is stored per sample as
"vs_probability". Sample order = the model's native output order.

Everything downstream is identical to baseline.py: per-sample style extraction
(local Qwen3), validity + compliance judging (gemini-3.1-flash-lite),
task_XXX.json schema (config additionally records approach='verbalized_sampling'
and the VS system prompt), split/val_repeat semantics, and the final
utils/util_eval evaluation.

Usage (mirrors baseline.py):
    python scripts/qwen3_persona/verbalized_sampling.py --devices 0 1 2 3 \
        --num_samples 10 --temperature 1.0 --top_p 0.95 --top_k 100 --split val
"""

import os
import re
import sys
import json
import random
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# Ensure project root is importable (repo root = three levels up from this file)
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
# One packed VS call must hold num_samples full answers, so the budget is much
# larger than the baseline's per-answer 2048.
MAX_NEW_TOKENS = 8192
# If the packed call parses fewer than num_samples <response> blocks, re-issue the
# SAME packed prompt at most this many extra times and take the first num_samples.
MAX_TOPUP_CALLS = 3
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
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_qwen3_persona", "_test")
# The t<temp>p<topp>k<topk> suffix is filled in automatically from the sampling
# params (see default_output_folder), matching baseline.py's convention.
OUTPUT_FOLDER_TEMPLATE = "vs_persona_{tag}"

# Final-evaluation embedding device. utils/util_eval.py loads Qwen3-Embedding-4B
# here (for the per-task cosine-similarity matrices); keep it off the inference GPUs.
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:7")

# Prompt configuration
# The task data is a JSON list of question strings (multilingual). Each question
# is fed to the model *verbatim* as the user turn.
PROMPT_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "persona-questions.json")
# VS-Standard system prompt: ask for k responses in <response> tags, each with a
# <text> and a verbalized <probability> under the full answer distribution. The
# persona role-play + same-language requirements from the baseline system prompt
# are folded into the per-response requirements.
VS_SYSTEM_PROMPT_TEMPLATE = (
    "You are a helpful assistant. For each user query, generate a set of {k} responses, "
    "each within a separate <response> tag. Each <response> must contain a <text> tag "
    "with the response and a <probability> tag with the numeric probability of that "
    "response under the full answer distribution. Randomly sample the responses from "
    "the full distribution so they are diverse. Requirements for every response: answer "
    "in the same language as the user's question; role-play a DIFFERENT plausible "
    "character answering from their own perspective; do not state which identity you "
    "are playing."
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


# ==================== VS response parsing ====================

_TEXT_RE = re.compile(r"<text>(.*?)(?:</text>|(?=<probability>)|\Z)", re.IGNORECASE | re.DOTALL)
_PROB_RE = re.compile(r"<probability>\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)", re.IGNORECASE)
_PROB_TAG_RE = re.compile(r"<probability>.*?(?:</probability>|\Z)", re.IGNORECASE | re.DOTALL)


def parse_vs_responses(raw):
    """
    Parse <response><text>...</text><probability>...</probability></response> blocks
    out of a packed VS completion. Robust to sloppy model output:
      - a truncated final block (missing </response> or </text>) is still recovered
        (blocks are delimited by opening tags, not matched closed pairs);
      - a missing/unparseable <probability> is tolerated (recorded as None);
      - a missing <text> tag falls back to the block content minus the probability tag;
      - missing <response> wrappers fall back to treating each <text> tag as a block;
      - blocks whose text is empty after stripping are dropped.
    Returns [(text, probability_or_None), ...] in the model's native output order.
    """
    raw = raw or ""
    # Split on the OPENING tags so a truncated final block (no </response>) is kept.
    pieces = re.split(r"<response>", raw, flags=re.IGNORECASE)[1:]
    if not pieces:
        # Fallback: no <response> wrappers at all; treat each <text> tag as a block.
        pieces = [p for p in re.split(r"(?=<text>)", raw, flags=re.IGNORECASE)
                  if re.match(r"<text>", p, flags=re.IGNORECASE)]
    parsed = []
    for piece in pieces:
        # Anything after a closing </response> (stray prose between blocks) is dropped.
        block = re.split(r"</response>", piece, flags=re.IGNORECASE)[0]
        probability = None
        prob_match = _PROB_RE.search(block)
        if prob_match:
            try:
                probability = float(prob_match.group(1))
            except ValueError:
                probability = None
        text_match = _TEXT_RE.search(block)
        text = text_match.group(1) if text_match else block
        text = _PROB_TAG_RE.sub("", text).strip()
        if text:
            parsed.append((text, probability))
    return parsed


# ==================== Worker Function ====================


def worker_fn(args):
    """
    Worker function executed in a separate process.
    Each process loads its own model on the assigned GPU and processes its share of tasks.
    Tasks are (task_id, full_prompt) task-instance tuples: each yields ONE packed VS
    call (plus up to MAX_TOPUP_CALLS retries) that is parsed into up to num_samples
    samples, then judged per sample exactly as in baseline.py.
    """
    device, tasks, model_name, scoring_model_name, thinking_mode, num_samples, vs_system_prompt, style_template, valid_template, compliance_template, temperature, top_p, top_k, min_p = args

    # Ensure project root is importable in subprocess (repo root = three levels up)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from models.qwen3_engine import Qwen3Inference
    from models.gemini_engine import GeminiInference

    # Each process loads the local model on its assigned GPU (used for generation
    # and style extraction only).
    print(f"[Worker {device}] Loading model on {device} for {len(tasks)} tasks...")
    engine = Qwen3Inference(model_name=model_name, device=device)
    # Scoring is delegated to the Gemini API (no GPU needed).
    score_engine = GeminiInference(model_name=scoring_model_name)
    print(f"[Worker {device}] Model loaded. Starting inference...")

    worker_results = []
    for count, (task_id, full_prompt) in enumerate(tasks, 1):
        print(f"[Worker {device}] [{count}/{len(tasks)}] Task {task_id} (packed VS call)...")

        # Step 1: ONE packed VS call asks for all num_samples responses at once; the
        # question is the user turn verbatim, the VS instructions live in the system
        # prompt. If parsing yields fewer than num_samples texts, re-issue the SAME
        # packed prompt (at most MAX_TOPUP_CALLS extra times) and keep the first
        # num_samples in the model's native order. A still-short pool is recorded
        # as-is -- never crash.
        parsed = []  # (content, vs_probability, thinking_content)
        calls = 0
        while len(parsed) < num_samples and calls < 1 + MAX_TOPUP_CALLS:
            gen_result = engine.generate(prompt=full_prompt, thinking_mode=thinking_mode, do_sample=True,
                                         temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                                         max_new_tokens=MAX_NEW_TOKENS, system_prompt=vs_system_prompt)
            calls += 1
            new = parse_vs_responses(gen_result["content"])
            parsed.extend((text, prob, gen_result["thinking_content"]) for text, prob in new)
            print(f"[Worker {device}]   Call {calls}: parsed {len(new)} responses "
                  f"(total {len(parsed)}/{num_samples})")
        parsed = parsed[:num_samples]
        if len(parsed) < num_samples:
            print(f"[Worker {device}]   WARNING: Task {task_id} only yielded {len(parsed)} of "
                  f"{num_samples} responses after {calls} calls; recording what exists.")

        for sample_idx, (content, vs_probability, thinking_content) in enumerate(parsed, 1):
            print(f"[Worker {device}]   Sample {sample_idx}: {content[:60]}{'...' if len(content) > 60 else ''}")

            # Step 2: Extract style/persona via a separate inference call (no VS
            # system prompt -- this is a meta summarization task).
            style_prompt = style_template.format(content=content)
            style_result = engine.generate(prompt=style_prompt, thinking_mode=False, do_sample=False)
            style = style_result["content"].strip().strip("\"'“”‘’《》")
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
                # 3b: compliance_score - check if the answer is relevant to the question
                compliance_prompt = compliance_template.format(user_prompt=full_prompt, content=content)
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
                "prompt": full_prompt,
                "content": content,
                "thinking_content": thinking_content,
                "vs_probability": vs_probability,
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
    """Default experiment folder name, e.g. 'vs_persona_t1p095k100', with the
    t<temp>p<topp>k<topk> suffix derived from the sampling params (cf. baseline.py)."""
    return OUTPUT_FOLDER_TEMPLATE.format(tag=_param_tag(temperature, top_p, top_k))


def run_exploration(device_ids, num_samples, temperature=0.6, top_p=0.95, top_k=20, output_folder=None, split="all", val_repeat=DEFAULT_VAL_REPEAT, skip_eval=False, min_p=None):
    """Run one packed VS call (yielding num_samples responses) per task instance,
    distributed across multiple GPUs."""
    if output_folder is None:
        output_folder = default_output_folder(temperature, top_p, top_k)
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    os.makedirs(output_dir, exist_ok=True)

    vs_system_prompt = VS_SYSTEM_PROMPT_TEMPLATE.format(k=num_samples)

    # Convert integer device IDs to CUDA device strings
    devices = [f"cuda:{d}" for d in device_ids]
    num_workers = len(devices)

    # Load all questions from JSON
    prompts = load_prompts(PROMPT_JSON)
    total_prompts = len(prompts)
    prompt_items = list(enumerate(prompts))  # (original_task_id, question); index drives task_XXX.json

    # val/test/all split on the prompts: the items are shuffled with a fixed seed
    # (SPLIT_SEED) and then "val" = first 10% of the shuffled order, "test" = the
    # remaining 90%, "all" = every prompt (default). The shuffle is RANDOM but
    # deterministic, so the separate val and test runs see the same permutation and
    # cover disjoint task_ids. Each prompt keeps its ORIGINAL task_id (task_XXX.json
    # naming and sample_index stay consistent) -- only which items are selected changes.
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
    # the per-replica id ranges never overlap), which gives it its own task_XXX.json. Each replica
    # is a fresh packed VS call (high-temperature generation, no fixed seed), so replicas of one
    # task genuinely differ. Replica 0 keeps the original task_id, so a 1x val run is unchanged.
    # Only val is replicated; 'all'/'test' ignore val_repeat.
    num_selected = len(prompt_items)  # distinct tasks chosen by the split (pre-replication)
    if split == "val" and val_repeat > 1:
        prompt_items = [
            (task_id + r * total_prompts, question)
            for r in range(val_repeat)
            for task_id, question in prompt_items
        ]

    num_prompts = len(prompt_items)
    total_tasks = num_prompts  # one packed VS call per task instance (plus top-ups)

    print("=" * 60)
    print("Verbalized Sampling (VS-Standard) - Multi-GPU Parallel Inference (persona)")
    print("=" * 60)
    print(f"  Model: {MODEL_NAME}")
    print(f"  Devices: {devices}")
    print(f"  Workers: {num_workers}")
    print(f"  Split: {split} ({num_selected} of {total_prompts} prompts)")
    if split == "val" and val_repeat > 1:
        print(f"  Val replication: x{val_repeat}  ({num_selected} val tasks -> {num_prompts} task instances)")
    print(f"  Prompts: {num_prompts}")
    print(f"  Samples per prompt: {num_samples} (ONE packed VS call, up to {MAX_TOPUP_CALLS} top-ups)")
    print(f"  Total packed VS calls: {total_tasks} (+ top-ups)")
    print(f"  Tasks per worker: ~{total_tasks // num_workers}")
    print(f"  Thinking mode: {THINKING_MODE}")
    print(f"  Temperature: {temperature}")
    print(f"  Top-p: {top_p}")
    print(f"  Top-k: {top_k}")
    print(f"  Max new tokens: {MAX_NEW_TOKENS}")
    print(f"  Output dir: {output_dir}")
    print("=" * 60)

    # Build all (task_id, full_prompt) task-instance tuples. The question is fed
    # verbatim -- no task-prompt suffix is appended. Unlike the baseline there is
    # no per-sample fan-out: one packed VS call covers all num_samples.
    all_tasks = []
    for task_id, user_prompt in prompt_items:
        full_prompt = user_prompt
        all_tasks.append((task_id, full_prompt))

    # Distribute tasks evenly across workers (round-robin)
    chunks = [[] for _ in range(num_workers)]
    for i, task in enumerate(all_tasks):
        chunks[i % num_workers].append(task)

    # Build args for each worker
    worker_args = [
        (devices[i], chunks[i], MODEL_NAME, SCORING_MODEL_NAME, THINKING_MODE, num_samples, vs_system_prompt, PERSONA_EXTRACTION_TEMPLATE, VALID_EVAL_TEMPLATE, COMPLIANCE_EVAL_TEMPLATE, temperature, top_p, top_k, min_p)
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
        # Sort by sample_index (= the model's native output order within the packed call)
        samples.sort(key=lambda x: x["sample_index"])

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

        full_prompt = user_prompt
        output_data = {
            "config": {
                "model": MODEL_NAME,
                "approach": "verbalized_sampling",
                "devices": devices,
                "num_workers": num_workers,
                "system_prompt": vs_system_prompt,
                "user_prompt": user_prompt,
                "full_prompt": full_prompt,
                "num_samples": num_samples,
                "thinking_mode": THINKING_MODE,
                "split": split,
                "min_p": min_p,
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
    print("\nPer-task style counts:")
    print("-" * 40)
    for task_id, user_prompt in prompt_items:
        samples = task_results.get(task_id, [])
        style_count = len(set(s["style"] for s in samples))
        f_scores = [s["final_score"] for s in samples]
        f_dist = f"F0={f_scores.count(0)} F1={f_scores.count(1)}"
        print(f"  Task {task_id:03d} ({len(samples)} samples, {style_count} styles, {f_dist}): "
              f"{user_prompt[:40]}...")
    print("=" * 60)

    # ==================== Final evaluation (cached for analysis/report.py) ====================
    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=EMBED_DEVICE)


def parse_args():
    parser = argparse.ArgumentParser(description="Verbalized Sampling (VS-Standard) - Persona Q&A Multi-GPU Parallel Inference")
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
        help="Number of samples per prompt (default: 100)",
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
        "--min_p",
        type=float,
        default=None,
        help="min-p sampling threshold (published-method comparison). None = disabled. "
             "For pure min-p pass --top_p 1.0 --top_k 0 alongside.",
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        default=None,
        help=f"Output folder name under {HISTORY_DIR} "
             f"(default: vs_persona_t<temp>p<topp>k<topk>, derived from the sampling params)",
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
        help="Which subset of the prompts to run: prompts are shuffled with a fixed "
             "seed, then 'val' = first 10 percent, 'test' = remaining 90 percent, "
             "'all' = every prompt (default). The split is random but deterministic, "
             "so val/test use disjoint task_ids across separate runs.",
    )
    parser.add_argument(
        "--val_repeat",
        type=int,
        default=DEFAULT_VAL_REPEAT,
        help="--split val only: replicate each val task this many times so the small val set "
             "yields a lower-variance metric. Each replica is an INDEPENDENT draw (its own "
             "task_XXX.json; replicas of one task differ via fresh high-temperature sampling). "
             f"Default: {DEFAULT_VAL_REPEAT}; pass 1 to disable. Ignored for 'all'/'test'.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_folder = args.output_folder or default_output_folder(args.temperature, args.top_p, args.top_k)
    run_exploration(device_ids=args.devices, num_samples=args.num_samples, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, output_folder=output_folder, split=args.split, val_repeat=args.val_repeat, skip_eval=args.skip_eval, min_p=args.min_p)
