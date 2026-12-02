"""
Verbalized Sampling (VS-Standard, Zhang et al. 2025) for the persona Q&A task,
gemini-3.5-flash backbone for BOTH generation and judging (paper Appendix A item 5).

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

Everything downstream is identical to baseline.py: per-sample style extraction,
validity + compliance judging (all via gemini-3.5-flash), task_XXX.json schema
(config additionally records approach='verbalized_sampling' and the VS system
prompt), split/val_repeat semantics, and the final utils/util_eval evaluation.

Usage (mirrors baseline.py):
    python scripts/gemini_persona/verbalized_sampling.py --num_workers 8 \
        --num_samples 10 --temperature 1.0 --top_p 0.95 --top_k 100 --split val
"""

import os
import re
import sys
import json
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

# Ensure project root is importable (repo root = three levels up from this file)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.gemini_engine import GeminiInference

# ==================== Configuration ====================
MODEL_NAME = "gemini-3.5-flash"
NUM_SAMPLES = 10
DEFAULT_NUM_WORKERS = 8
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 100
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
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_gemini_persona", "_test")
OUTPUT_FOLDER_TEMPLATE = "vs_persona_{tag}"

# Final-evaluation embedding device. utils/util_eval.py loads Qwen3-Embedding-4B
# here (for the per-task cosine-similarity matrices); keep it off the inference GPUs.
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:7")

# Prompt configuration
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


# ==================== Task Processing ====================


def process_task(engine, task_id, full_prompt, num_samples, vs_system_prompt, style_template,
                 valid_template, compliance_template, temperature, top_p, top_k):
    """Process a whole task instance (task_id, prompt) using the Gemini API: ONE packed
    VS call (plus up to MAX_TOPUP_CALLS retries), then per-response judging identical to
    baseline.py's process_task. Returns a list of sample dicts (possibly short/empty)."""

    # Step 1: ONE packed VS call asks for all num_samples responses at once; the
    # question is the user turn verbatim, the VS instructions live in the system
    # prompt (default max_new_tokens). A failed API call consumes one attempt and
    # contributes zero responses. A still-short pool is recorded as-is -- never crash.
    parsed = []  # (content, vs_probability)
    calls = 0
    while len(parsed) < num_samples and calls < 1 + MAX_TOPUP_CALLS:
        gen_result = engine.generate(
            prompt=full_prompt, do_sample=True,
            temperature=temperature, top_p=top_p, top_k=top_k,
            system_prompt=vs_system_prompt, thinking_budget=0)
        calls += 1
        if gen_result.get("error"):
            print(f"  [Task {task_id}] Packed VS call {calls} failed: {gen_result['error']}")
            continue
        new = parse_vs_responses(gen_result["content"])
        parsed.extend(new)
        print(f"  [Task {task_id}] Call {calls}: parsed {len(new)} responses "
              f"(total {len(parsed)}/{num_samples})")
    parsed = parsed[:num_samples]
    if len(parsed) < num_samples:
        print(f"  [Task {task_id}] WARNING: only {len(parsed)} of {num_samples} responses "
              f"after {calls} calls; recording what exists.")

    samples = []
    for sample_idx, (content, vs_probability) in enumerate(parsed, 1):
        print(f"  [Task {task_id}, Sample {sample_idx}] Content: {content[:60]}{'...' if len(content) > 60 else ''}")

        # Step 2: Extract style/persona via a separate call (no VS system prompt).
        style_prompt = style_template.format(content=content)
        style_result = engine.generate(prompt=style_prompt, thinking_budget=0)
        style = style_result["content"].strip().strip("\"'""''《》") if not style_result.get("error") else ""
        print(f"  [Task {task_id}, Sample {sample_idx}] Style: {style}")

        # Step 3: Quality evaluation - two independent dimensions
        def _parse_binary(raw):
            for ch in raw:
                if ch in "01":
                    return int(ch)
            return -1

        # 3a: valid_score
        valid_prompt = valid_template.format(content=content)
        valid_result = engine.generate(prompt=valid_prompt, thinking_budget=0)
        if valid_result.get("error"):
            print(f"  [Task {task_id}, Sample {sample_idx}] Valid scoring failed: {valid_result['error']}")
            valid_score = -1
        else:
            valid_score = _parse_binary(valid_result["content"].strip())

        if valid_score <= 0:
            compliance_score = -1
        else:
            # 3b: compliance_score
            compliance_prompt = compliance_template.format(user_prompt=full_prompt, content=content)
            compliance_result = engine.generate(prompt=compliance_prompt, thinking_budget=0)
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

        samples.append({
            "task_id": task_id,
            "sample_index": sample_idx,
            "prompt": full_prompt,
            "content": content,
            "vs_probability": vs_probability,
            "style": style,
            "valid_score": valid_score,
            "compliance_score": compliance_score,
            "final_score": final_score,
        })

    return samples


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
    Compute the dashboard metrics with utils/util_eval.evaluate_all.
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
    def fmt(x):
        return ("%g" % x).replace(".", "")
    return f"t{fmt(temperature)}p{fmt(top_p)}k{fmt(top_k)}"


def default_output_folder(temperature, top_p, top_k):
    return OUTPUT_FOLDER_TEMPLATE.format(tag=_param_tag(temperature, top_p, top_k))


def run_exploration(num_samples, num_workers, temperature=1.0, top_p=0.95, top_k=100,
                    output_folder=None, split="all", val_repeat=DEFAULT_VAL_REPEAT, skip_eval=False):
    """Run one packed VS call (yielding num_samples responses) per task instance using
    the Gemini API with thread-based concurrency."""
    if output_folder is None:
        output_folder = default_output_folder(temperature, top_p, top_k)
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    os.makedirs(output_dir, exist_ok=True)

    vs_system_prompt = VS_SYSTEM_PROMPT_TEMPLATE.format(k=num_samples)

    # Load all questions from JSON
    prompts = load_prompts(PROMPT_JSON)
    total_prompts = len(prompts)
    prompt_items = list(enumerate(prompts))

    # val/test/all split
    if split in ("val", "test"):
        shuffled = list(prompt_items)
        random.Random(SPLIT_SEED).shuffle(shuffled)
        n_val = round(0.1 * len(shuffled))
        prompt_items = shuffled[:n_val] if split == "val" else shuffled[n_val:]
    elif split != "all":
        raise ValueError(f"Unknown --split {split!r} (expected 'all', 'val', or 'test')")

    # Val replication
    num_selected = len(prompt_items)
    if split == "val" and val_repeat > 1:
        prompt_items = [
            (task_id + r * total_prompts, question)
            for r in range(val_repeat)
            for task_id, question in prompt_items
        ]

    num_prompts = len(prompt_items)
    total_tasks = num_prompts  # one packed VS call per task instance (plus top-ups)

    print("=" * 60)
    print("Verbalized Sampling (VS-Standard) - Gemini API Parallel Inference (persona)")
    print("=" * 60)
    print(f"  Model: {MODEL_NAME}")
    print(f"  Workers: {num_workers}")
    print(f"  Split: {split} ({num_selected} of {total_prompts} prompts)")
    if split == "val" and val_repeat > 1:
        print(f"  Val replication: x{val_repeat}  ({num_selected} val tasks -> {num_prompts} task instances)")
    print(f"  Prompts: {num_prompts}")
    print(f"  Samples per prompt: {num_samples} (ONE packed VS call, up to {MAX_TOPUP_CALLS} top-ups)")
    print(f"  Total packed VS calls: {total_tasks} (+ top-ups)")
    print(f"  Temperature: {temperature}")
    print(f"  Top-p: {top_p}")
    print(f"  Top-k: {top_k}")
    print(f"  Output dir: {output_dir}")
    print("=" * 60)

    # Initialize the Gemini engine (shared across threads)
    engine = GeminiInference(model_name=MODEL_NAME)

    # Build all task instances (one packed VS call each; no per-sample fan-out)
    all_tasks = [(task_id, user_prompt) for task_id, user_prompt in prompt_items]

    # Process task instances concurrently
    all_results = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(
                process_task, engine, task_id, full_prompt, num_samples,
                vs_system_prompt, PERSONA_EXTRACTION_TEMPLATE,
                VALID_EVAL_TEMPLATE, COMPLIANCE_EVAL_TEMPLATE,
                temperature, top_p, top_k
            ): task_id
            for task_id, full_prompt in all_tasks
        }
        for future in as_completed(futures):
            task_id = futures[future]
            try:
                results = future.result()
                all_results.extend(results)
            except Exception as e:
                print(f"[Main] Task {task_id} failed: {e}")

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
                "approach": "verbalized_sampling",
                "num_workers": num_workers,
                "system_prompt": vs_system_prompt,
                "user_prompt": user_prompt,
                "full_prompt": user_prompt,
                "num_samples": num_samples,
                "split": split,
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

    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=EMBED_DEVICE)


def parse_args():
    parser = argparse.ArgumentParser(description="Verbalized Sampling (VS-Standard) - Persona Q&A (Gemini API)")
    parser.add_argument("--num_samples", type=int, default=NUM_SAMPLES,
                        help="Number of samples per prompt")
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
    parser.add_argument("--split", type=str, choices=["all", "val", "test"], default="all",
                        help="Which subset of prompts to run (val=10%%, test=90%%, all=100%%)")
    parser.add_argument("--val_repeat", type=int, default=DEFAULT_VAL_REPEAT,
                        help=f"Val replication factor (default: {DEFAULT_VAL_REPEAT})")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_folder = args.output_folder or default_output_folder(args.temperature, args.top_p, args.top_k)
    run_exploration(
        num_samples=args.num_samples, num_workers=args.num_workers,
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        output_folder=output_folder, split=args.split,
        val_repeat=args.val_repeat, skip_eval=args.skip_eval)
