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

# This file lives at scripts/llama3_design/, two levels below the repo root. Put the repo root on
# sys.path so `import models` / `import utils` resolve and the shared data/ dir is found,
# exactly as the root-level scripts do. The script's own dir is added first so any sibling
# imports resolve to the design copy (not a same-named module at the repo root). Outputs stay
# local to this design directory.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir, os.pardir))
for _p in (_PROJECT_ROOT, _SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.paper_prompts import CONDITIONED_PROMPTS
from models.paper_config import LLAMA_MODEL

# ==================== Configuration ====================
MODEL_NAME = LLAMA_MODEL
# Scoring is done via the Gemini API (gemini_engine.py), not the local
# Llama-3 model. This is the Gemini model id used for the quality-eval calls.
SCORING_MODEL_NAME = "gemini-3.5-flash"
DEFAULT_DEVICES = [0]
THINKING_MODE = False  # For open-ended creative design proposals, disable thinking for concise outputs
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
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_llama3_design", "_test")
# The t<temp>p<topp>k<topk> suffix is filled in automatically from the sampling
# params (see default_output_folder), matching explore_sampling.py's convention.
OUTPUT_FOLDER_TEMPLATE = "baseprompt_llama3_{tag}"

# Final-evaluation embedding device. utils/util_eval.py loads Qwen3-Embedding-4B
# here (for the per-task cosine-similarity matrices); keep it off the inference GPUs.
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:0")

# Prompt configuration
# The task data is a JSON list of design requests (field "rewritten_request", English).
PROMPT_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "design_creative_prompts_full.json")

# Unlike baseline.py (which leaves the style implicit -- a single high-temperature generation
# produces whatever style emerges), baseprompt.py is a TWO-STEP pipeline: it first *samples* a
# distinct design style for the request, then writes the design proposal conditioned on that
# explicit style. The diversity therefore comes from the explicitly-sampled style rather than
# from sampling the copy alone.

# The style and the request are combined into a single normal user prompt (the {style} slot is
# filled with the sampled style, the {user_prompt} slot with the request) -- NO system prompt.
PROMPT_TEMPLATE = CONDITIONED_PROMPTS["design"]
# Step 0: sample a distinct design style for the request (sampling enabled).
STYLE_GENERATION_TEMPLATE = (
    "Generate a single distinct, specific design style for the design proposal answering the "
    "following request -- it can be any kind of style, as long as a professional designer could "
    "genuinely adopt its philosophy to address the request constructively.\n\n"
    "Request: {user_prompt}\n\n"
    "The style will be used ONLY as a creative lens for the design thinking -- not an "
    "anti-design or joke format that mocks, dismisses, or refuses the request. Prefer styles "
    "that read clear and natural rather than flowery or overwrought.\n\n"
    "Output exactly ONE line in English: the style name, a colon, then one sentence describing "
    "the style's philosophy and creative approach (describe HOW it approaches design -- do not "
    "write the proposal itself). Do not begin the line with the words 'style' or 'style name'. "
    "Plain text only -- no markdown, no bullet points, no numbering, no introduction; do not "
    "write the design proposal itself, and do not repeat the request.\n\n"
    "Output:"
)
# Chinese-instruction twins: SAME requirements, translated. REFERENCE-ONLY -- at runtime EVERY
# request goes through the English templates above (the poster campaign's "v7" lesson: Llama-3-8B
# leaks languages and its written Chinese is weak, so forcing English output is the only reliable
# setting). The twins and the _is_zh helper are kept solely for reference / future per-language
# routing; nothing below is used at runtime.
_ZH_CHAR_RE = re.compile(r"[一-鿿]")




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
    """Take the first non-empty line of a style generation, strip wrapping marks and any
    literal 'style name:'-type label the model echoed from the format instruction."""
    _label = re.compile(r"^(?:design\s+)?(?:style\s*(?:name)?|风格名?称?)\s*[:：]\s*", re.I)
    for line in raw.strip().splitlines():
        line = line.strip().strip(_STRIP_CHARS).strip()
        line = _label.sub("", line).strip().strip(_STRIP_CHARS).strip()
        if line:
            return line
    return raw.strip().strip(_STRIP_CHARS).strip()


# ==================== Worker Function ====================


def worker_fn(args):
    """
    Worker function executed in a separate process.
    Each process loads its own model on the assigned GPU and processes its share of tasks.
    Tasks are (task_id, user_prompt, sample_idx) tuples.

    Per sample: (0) sample a distinct design style, (1) write the design proposal conditioned on
    that style, then the same downstream pipeline as baseline.py. The style sampled in Step 0 is
    NOT leaked into Step 2 -- the style is re-analyzed independently from the copy alone.
    """
    (device, tasks, model_name, scoring_model_name, thinking_mode, prompt_template,
     style_generation_template, style_template,
     valid_template, compliance_template, temperature, top_p, top_k) = args

    # Ensure the repo root is importable in the subprocess (for `import models`).
    project_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from models.llama3_engine import Llama3Inference
    from models.gemini_engine import GeminiInference

    # Each process loads the local model on its assigned GPU (used for style sampling,
    # design-proposal generation and style extraction only).
    print(f"[Worker {device}] Loading model on {device} for {len(tasks)} tasks...")
    engine = Llama3Inference(model_name=model_name, device=device)
    # Scoring is delegated to the Gemini API (no GPU needed).
    score_engine = GeminiInference(model_name=scoring_model_name)
    print(f"[Worker {device}] Model loaded. Starting inference...")

    worker_results = []
    for count, (task_id, user_prompt, sample_idx) in enumerate(tasks, 1):
        print(f"[Worker {device}] [{count}/{len(tasks)}] Task {task_id}, Sample {sample_idx}...")

        # Step 0: Sample a distinct design style (sampling enabled for diversity).
        # v7: ALL requests use the English templates and English proposals (Llama-3-8B writes
        # English even under Chinese instructions; forcing real Chinese exposes its weak zh
        # fluency -- see the 20260703 poster campaign log). ZH twins kept for reference.
        style_gen_prompt = style_generation_template.format(user_prompt=user_prompt)
        style_gen_result = engine.generate(prompt=style_gen_prompt, thinking_mode=False, do_sample=True,
                                           temperature=temperature, top_p=top_p, top_k=top_k,
                                           max_new_tokens=256)
        generated_style = _clean_style(style_gen_result["content"])
        print(f"[Worker {device}]   Generated style: {generated_style[:60]}")

        # Step 1: Write the design proposal conditioned on the sampled style (sampling enabled). The style
        # and the request are combined into a single normal user prompt (no system prompt).
        gen_prompt = prompt_template.format(style=generated_style, user_prompt=user_prompt)
        gen_result = engine.generate(prompt=gen_prompt, thinking_mode=thinking_mode, do_sample=True,
                                     temperature=temperature, top_p=top_p, top_k=top_k,
                                     max_new_tokens=2048)
        content = gen_result["content"]
        print(f"[Worker {device}]   Content: {content[:60]}{'...' if len(content) > 60 else ''}")

        # Step 2: Extract style via a separate inference call (no style system prompt -- this
        # is a meta summarization task).
        # Note: the style sampled in Step 0 is intentionally NOT provided here -- the model
        # re-analyzes the style from the copy itself, so the pre-conditioned style is not leaked.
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
            # 3b: compliance_score - check if the design proposal is relevant to the request.
            # Judge against the raw request (not the style-conditioned prompt), since
            # compliance is about whether the copy addresses what the user asked for.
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
            "full_prompt": gen_prompt,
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
    """Default experiment folder name, e.g. 'baseprompt_llama3_t1p095k100', with the
    t<temp>p<topp>k<topk> suffix derived from the sampling params (cf. explore_sampling.py)."""
    return OUTPUT_FOLDER_TEMPLATE.format(tag=_param_tag(temperature, top_p, top_k))


def run_exploration(device_ids, num_samples, temperature=DEFAULT_TEMPERATURE, top_p=DEFAULT_TOP_P, top_k=DEFAULT_TOP_K, output_folder=None, split="test", val_repeat=DEFAULT_VAL_REPEAT, skip_eval=False):
    """Run N samples for each request, distributed across multiple GPUs."""
    if output_folder is None:
        output_folder = os.path.join("paper", split, default_output_folder(temperature, top_p, top_k))
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    os.makedirs(output_dir, exist_ok=True)

    # Convert integer device IDs to CUDA device strings
    devices = [f"cuda:{d}" for d in device_ids]
    num_workers = len(devices)

    # Load all requests from the design JSON
    prompts = load_prompts(PROMPT_JSON)
    total_prompts = len(prompts)
    prompt_items = list(enumerate(prompts))  # (original_task_id, user_prompt); index drives task_XXX.json

    # val/test/all split on the prompts: the items are shuffled with a fixed seed
    # (SPLIT_SEED) and then "val" = first 10% of the shuffled order, "test" = the
    # remaining 90% (default), "all" = every prompt. The shuffle is RANDOM but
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
    # re-samples its own style (Step 0) and copy fresh (high-temperature, no fixed seed), so
    # replicas of one task genuinely differ. Replica 0 keeps the original task_id, so a 1x val run
    # is unchanged. Only val is replicated; 'all'/'test' ignore val_repeat.
    num_selected = len(prompt_items)  # distinct tasks chosen by the split (pre-replication)
    if split == "val" and val_repeat > 1:
        prompt_items = [
            (task_id + r * total_prompts, question)
            for r in range(val_repeat)
            for task_id, question in prompt_items
        ]

    num_prompts = len(prompt_items)
    total_tasks = num_prompts * num_samples

    print("=" * 60)
    print("Exploration Decoding (Prompt-based styles) - Multi-GPU Parallel Inference")
    print("=" * 60)
    print(f"  Model: {MODEL_NAME}")
    print(f"  Devices: {devices}")
    print(f"  Workers: {num_workers}")
    print(f"  Split: {split} ({num_selected} of {total_prompts} prompts)")
    if split == "val" and val_repeat > 1:
        print(f"  Val replication: x{val_repeat}  ({num_selected} val tasks -> {num_prompts} task instances)")
    print(f"  Prompts: {num_prompts}")
    print(f"  Samples per prompt: {num_samples}")
    print(f"  Total generation tasks: {total_tasks}")
    print(f"  Tasks per worker: ~{total_tasks // num_workers}")
    print(f"  Thinking mode: {THINKING_MODE}")
    print(f"  Temperature: {temperature}")
    print(f"  Top-p: {top_p}")
    print(f"  Top-k: {top_k}")
    print(f"  Output dir: {output_dir}")
    print("=" * 60)

    # Build all (task_id, user_prompt, sample_idx) tuples.
    # Each sample first samples its own style, then writes a copy conditioned on it.
    all_tasks = []
    for task_id, user_prompt in prompt_items:
        for sample_idx in range(1, num_samples + 1):
            all_tasks.append((task_id, user_prompt, sample_idx))

    # Distribute tasks evenly across workers (round-robin)
    chunks = [[] for _ in range(num_workers)]
    for i, task in enumerate(all_tasks):
        chunks[i % num_workers].append(task)

    # Build args for each worker
    worker_args = [
        (devices[i], chunks[i], MODEL_NAME, SCORING_MODEL_NAME, THINKING_MODE, PROMPT_TEMPLATE,
         STYLE_GENERATION_TEMPLATE, STYLE_EXTRACTION_TEMPLATE,
         VALID_EVAL_TEMPLATE, COMPLIANCE_EVAL_TEMPLATE, temperature, top_p, top_k)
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

    # Re-assert the output dir before saving: generation takes many minutes and the networked
    # /mnt/cpfs volume has been observed to drop the (empty) dir mid-run, crashing the save and
    # discarding a finished generation pass. Cheap insurance against a momentary FS blip.
    os.makedirs(output_dir, exist_ok=True)

    # Save each task as a separate file
    for task_id, user_prompt in prompt_items:
        samples = task_results.get(task_id, [])
        # Sort by sample_index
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

        output_data = {
            "config": {
                "model": MODEL_NAME,
                "devices": devices,
                "num_workers": num_workers,
                "prompt_template": PROMPT_TEMPLATE,
                "style_generation_template": STYLE_GENERATION_TEMPLATE,
                "user_prompt": user_prompt,
                "num_samples": num_samples,
                "thinking_mode": THINKING_MODE,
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

    # ==================== Final evaluation (cached for analysis/report.py) ====================
    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=EMBED_DEVICE)


def parse_args():
    parser = argparse.ArgumentParser(description="Exploration Decoding (Prompt-based styles) - Design Proposal Multi-GPU Parallel Inference")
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
        help=f"Number of samples per prompt (default: {NUM_SAMPLES})",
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
             f"(default: baseprompt_llama3_t<temp>p<topp>k<topk>, derived from the sampling params)",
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
        help="Which subset of the prompts to run: prompts are shuffled with a fixed "
             "seed, then 'val' = first 10 percent, 'test' = remaining 90 percent, "
             "'all' = every prompt. The split is random but deterministic, "
             "so val/test use disjoint task_ids across separate runs.",
    )
    parser.add_argument(
        "--val_repeat",
        type=int,
        default=DEFAULT_VAL_REPEAT,
        help="--split val only: replicate each val task this many times so the small val set "
             "yields a lower-variance metric. Each replica is an INDEPENDENT draw (its own "
             "task_XXX.json; replicas of one task differ via fresh style + copy sampling). "
             f"Default: {DEFAULT_VAL_REPEAT}; pass 1 to disable. Ignored for 'all'/'test'.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_folder = args.output_folder
    run_exploration(device_ids=args.devices, num_samples=args.num_samples, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, output_folder=output_folder, split=args.split, val_repeat=args.val_repeat, skip_eval=args.skip_eval)
