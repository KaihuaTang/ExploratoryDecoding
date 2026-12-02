import os
import sys
import json
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

# Ensure project root is importable (two levels up from scripts/gemini_persona/)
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
# Single fixed RNG seed shared by both random procedures: (1) the val/test split shuffle and
# (2) Phase A's per-prompt persona draw.
RANDOM_SEED = 42
DEFAULT_VAL_REPEAT = 10
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_gemini_persona", "_test")
OUTPUT_FOLDER_TEMPLATE = "promptplus_gt_persona_{tag}"

# Final-evaluation embedding device.
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:7")

# Prompt configuration
PROMPT_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "persona-questions.json")
# Persona pool source: the interview corpus.
PERSONA_INTERVIEW_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "persona-interview.json")

# System prompt for the answer step.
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

_STRIP_CHARS = "\"'""''《》"


# ==================== Task Processing ====================


def process_task(engine, task_id, user_prompt, sample_idx, generated_style, system_prompt,
                 style_template, valid_template, compliance_template, temperature, top_p, top_k):
    """Process a single (task_id, prompt, persona) pair using the Gemini API."""

    # Step 1: Generate the answer conditioned on the pre-assigned persona.
    persona_system_prompt = system_prompt.format(persona=generated_style)
    gen_result = engine.generate(
        prompt=user_prompt, do_sample=True,
        temperature=temperature, top_p=top_p, top_k=top_k,
        max_new_tokens=2048, system_prompt=persona_system_prompt, thinking_budget=0)
    if gen_result.get("error"):
        print(f"  [Task {task_id}, Sample {sample_idx}] Generation failed: {gen_result['error']}")
        return None
    content = gen_result["content"]
    print(f"  [Task {task_id}, Sample {sample_idx}] Content: {content[:60]}{'...' if len(content) > 60 else ''}")

    # Step 2: Extract style/persona via a separate call.
    style_prompt = style_template.format(content=content)
    style_result = engine.generate(prompt=style_prompt, thinking_budget=0)
    style = style_result["content"].strip().strip(_STRIP_CHARS) if not style_result.get("error") else ""
    print(f"  [Task {task_id}, Sample {sample_idx}] Style: {style}")

    # Step 3: Quality evaluation
    def _parse_binary(raw):
        for ch in raw:
            if ch in "01":
                return int(ch)
        return -1

    valid_prompt = valid_template.format(content=content)
    valid_result = engine.generate(prompt=valid_prompt, thinking_budget=0)
    if valid_result.get("error"):
        valid_score = -1
    else:
        valid_score = _parse_binary(valid_result["content"].strip())

    if valid_score <= 0:
        compliance_score = -1
    else:
        compliance_prompt = compliance_template.format(user_prompt=user_prompt, content=content)
        compliance_result = engine.generate(prompt=compliance_prompt, thinking_budget=0)
        if compliance_result.get("error"):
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
        "system_prompt": persona_system_prompt,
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
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of question strings in {json_path}, got {type(data).__name__}")
    return [str(q).strip() for q in data]


def load_persona_descriptions(json_path):
    """Load the persona pool from the interview corpus."""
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
    """Run N samples for each question using the Gemini API with thread-based concurrency."""
    if output_folder is None:
        output_folder = default_output_folder(temperature, top_p, top_k)
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    os.makedirs(output_dir, exist_ok=True)

    prompts = load_prompts(PROMPT_JSON)
    total_prompts = len(prompts)
    prompt_items = list(enumerate(prompts))

    # val/test/all split
    if split in ("val", "test"):
        shuffled = list(prompt_items)
        random.Random(RANDOM_SEED).shuffle(shuffled)
        n_val = round(0.1 * len(shuffled))
        prompt_items = shuffled[:n_val] if split == "val" else shuffled[n_val:]
    elif split != "all":
        raise ValueError(f"Unknown --split {split!r} (expected 'all', 'val', or 'test')")

    num_selected = len(prompt_items)
    if split == "val" and val_repeat > 1:
        prompt_items = [
            (task_id + r * total_prompts, question)
            for r in range(val_repeat)
            for task_id, question in prompt_items
        ]

    num_prompts = len(prompt_items)

    print("=" * 60)
    print("Exploration Decoding (Prompt-PLUS: personas from the interview corpus) - Gemini API")
    print("=" * 60)
    print(f"  Model: {MODEL_NAME}")
    print(f"  Workers: {num_workers}")
    print(f"  Split: {split} ({num_selected} of {total_prompts} prompts)")
    if split == "val" and val_repeat > 1:
        print(f"  Val replication: x{val_repeat}  ({num_selected} val tasks -> {num_prompts} task instances)")
    print(f"  Prompts: {num_prompts}")
    print(f"  Samples (== distinct personas) per prompt: {num_samples}")
    print(f"  Temperature: {temperature}")
    print(f"  Top-p: {top_p}")
    print(f"  Top-k: {top_k}")
    print(f"  Output dir: {output_dir}")
    print("=" * 60)

    # Initialize the Gemini engine
    engine = GeminiInference(model_name=MODEL_NAME)

    # ==================== Phase A: draw the persona pool from the interview corpus ====================
    persona_pool = load_persona_descriptions(PERSONA_INTERVIEW_JSON)
    pool_size = len(persona_pool)
    print(f"\n[Main] Phase A: loaded {pool_size} persona descriptions from {PERSONA_INTERVIEW_JSON}.")
    if num_samples > pool_size:
        raise ValueError(
            f"num_samples ({num_samples}) exceeds the {pool_size} persona descriptions in "
            f"{PERSONA_INTERVIEW_JSON}; cannot draw {num_samples} distinct personas per prompt."
        )
    # Each prompt draws its own random subset using a per-task RNG (RANDOM_SEED + task_id).
    style_pools = {
        task_id: random.Random(RANDOM_SEED + task_id).sample(persona_pool, num_samples)
        for task_id, _ in prompt_items
    }
    print(f"[Main] Each of the {num_prompts} prompts drew a random subset of {num_samples} "
          f"persona descriptions from the {pool_size}-description corpus.")

    # ==================== Phase B: generate answers ====================
    all_tasks = []
    for task_id, user_prompt in prompt_items:
        for sample_idx, style in enumerate(style_pools.get(task_id, []), 1):
            all_tasks.append((task_id, user_prompt, sample_idx, style))

    total_tasks = len(all_tasks)
    print(f"\n[Main] Phase B: generating answers for {total_tasks} (prompt, distinct-persona) pairs...")

    all_results = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(
                process_task, engine, task_id, user_prompt, sample_idx, style,
                SYSTEM_PROMPT, PERSONA_EXTRACTION_TEMPLATE,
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

        task_personas = style_pools.get(task_id, [])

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
                "num_workers": num_workers,
                "system_prompt": SYSTEM_PROMPT,
                "persona_source": PERSONA_INTERVIEW_JSON,
                "user_prompt": user_prompt,
                "num_samples": num_samples,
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

    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=EMBED_DEVICE)


def parse_args():
    parser = argparse.ArgumentParser(description="Exploration Decoding (Prompt-PLUS: personas from interview corpus) - Gemini API")
    parser.add_argument("--num_samples", type=int, default=NUM_SAMPLES,
                        help="Number of samples (== distinct personas) per prompt")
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
    parser.add_argument("--template", type=str, choices=["plain", "v3"], default="plain",
                        help="Conditioning system prompt: 'plain' = historical oracle prose "
                             "(default); 'v3' = shared V3 prose (template-matched oracle).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.template == "v3":
        SYSTEM_PROMPT = SYSTEM_PROMPT_V3
    output_folder = args.output_folder or default_output_folder(args.temperature, args.top_p, args.top_k)
    run_exploration(
        num_samples=args.num_samples, num_workers=args.num_workers,
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        output_folder=output_folder, split=args.split,
        val_repeat=args.val_repeat, skip_eval=args.skip_eval)
