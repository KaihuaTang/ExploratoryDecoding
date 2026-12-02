import os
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

from models.paper_prompts import DIRECT_PROMPTS
from models.gemini_engine import GeminiInference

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
OUTPUT_FOLDER_TEMPLATE = "baseline_chatgpt_{tag}"

# Final-evaluation embedding device.
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:0")

# Prompt configuration
# The task data is a JSON list of design requests (field "rewritten_request", English). The creative
# design-style role-play + same-language instruction is combined with the request into a single
# normal user prompt (PROMPT_TEMPLATE below) -- NO system prompt is used.
PROMPT_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "design_creative_prompts_full.json")
# Prompt template: make the model randomly adopt a distinctive design style, then write the
# design proposal in that style, in the *same language* as the request, with the request itself appended
# at the end ({user_prompt}). The diversity of styles is left to high-temperature sampling -- that
# is exactly the phenomenon this baseline measures (do distinct styles emerge, or just lexical
# noise?).
PROMPT_TEMPLATE = DIRECT_PROMPTS["design"]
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

_STRIP_CHARS = "\"'“”‘’《》"


# ==================== Task Processing ====================


def process_task(gen_engine, judge_engine, task_id, user_prompt, sample_idx, prompt_template, style_template,
                 valid_template, compliance_template, temperature, top_p, top_k):
    """Process a single (task_id, request, sample_idx) using the ChatGPT API.

    gen_engine (the model under test) produces the candidate design proposal; judge_engine (pinned)
    handles the post-hoc style-extraction proxy and the validity/compliance scoring."""

    # Step 1: Generate the design proposal. The creative-style role-play + same-language instruction
    # is combined with the request into a single normal user prompt (no system prompt). [GENERATION model]
    gen_prompt = prompt_template.format(user_prompt=user_prompt)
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
        # 3b: compliance_score, judged against the raw request (not the style-instruction prompt). [JUDGE model]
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
        "prompt": user_prompt,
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
                    model=MODEL_NAME, judge_model="gemini-3.5-flash", num_prompts=None):
    """Run N samples for each request using the ChatGPT API with thread-based concurrency.

    model      -- generation model under test (produces the candidate design proposal).
    judge_model -- pinned model for the style-extraction proxy + validity/compliance scoring.
    num_prompts -- optional cap: keep only the first N prompts after the split (smoke-test screen)."""
    if output_folder is None:
        output_folder = os.path.join("paper", split, default_output_folder(temperature, top_p, top_k))
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    os.makedirs(output_dir, exist_ok=True)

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
    total_tasks = num_prompts * num_samples

    print("=" * 60)
    print("Exploration Decoding - ChatGPT API Parallel Inference (design proposal)")
    print("=" * 60)
    print(f"  Model (generation): {model}")
    print(f"  Judge model (pinned): {judge_model}")
    print(f"  Workers: {num_workers}")
    print(f"  Split: {split} ({num_selected} of {total_prompts} prompts)")
    if split == "val" and val_repeat > 1:
        print(f"  Val replication: x{val_repeat}  ({num_selected} val tasks -> {num_prompts} task instances)")
    print(f"  Prompts: {num_prompts}")
    print(f"  Samples per prompt: {num_samples}")
    print(f"  Total generation tasks: {total_tasks}")
    print(f"  Temperature: {temperature}")
    print(f"  Top-p: {top_p}")
    print(f"  Top-k: {top_k}")
    print(f"  Output dir: {output_dir}")
    print("=" * 60)

    # Initialize the generation engine (model under test) and the judge engine (pinned), both
    # shared across threads. Reuse a single object when the two names coincide to save connections.
    gen_engine = ChatGPTFallbackInference(model_name=model)
    judge_engine = (GeminiInference(model_name=judge_model) if judge_model.startswith("gemini-")
                    else ChatGPTFallbackInference(model_name=judge_model))

    # Build all tasks
    all_tasks = []
    for task_id, user_prompt in prompt_items:
        for sample_idx in range(1, num_samples + 1):
            all_tasks.append((task_id, user_prompt, sample_idx))

    # Process tasks concurrently
    all_results = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(
                process_task, gen_engine, judge_engine, task_id, user_prompt, sample_idx,
                PROMPT_TEMPLATE, STYLE_EXTRACTION_TEMPLATE,
                VALID_EVAL_TEMPLATE, COMPLIANCE_EVAL_TEMPLATE,
                temperature, top_p, top_k
            ): (task_id, sample_idx)
            for task_id, user_prompt, sample_idx in all_tasks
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

        full_prompt = PROMPT_TEMPLATE.format(user_prompt=user_prompt)
        output_data = {
            "config": {
                "model": model,
                "judge_model": judge_model,
                "num_workers": num_workers,
                "prompt_template": PROMPT_TEMPLATE,
                "user_prompt": user_prompt,
                "full_prompt": full_prompt,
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
    parser = argparse.ArgumentParser(description="Exploration Decoding - Design Proposal (ChatGPT API)")
    parser.add_argument("--model", type=str, default=MODEL_NAME,
                        help=f"Generation model under test (default: {MODEL_NAME})")
    parser.add_argument("--judge_model", type=str, default="gemini-3.5-flash",
                        help=f"Judge model, pinned for comparable scoring (default: {MODEL_NAME})")
    parser.add_argument("--num_prompts", type=int, default=None,
                        help="Limit to the first N prompts after the split (smoke-test screen)")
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
    parser.add_argument("--split", type=str, choices=["all", "val", "test"], default="test",
                        help="Which subset of prompts to run (val=10%%, test=90%%, all=100%%)")
    parser.add_argument("--val_repeat", type=int, default=DEFAULT_VAL_REPEAT,
                        help=f"Val replication factor (default: {DEFAULT_VAL_REPEAT})")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_folder = args.output_folder
    run_exploration(
        num_samples=args.num_samples, num_workers=args.num_workers,
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        output_folder=output_folder, split=args.split,
        val_repeat=args.val_repeat, skip_eval=args.skip_eval,
        model=args.model, judge_model=args.judge_model, num_prompts=args.num_prompts)
