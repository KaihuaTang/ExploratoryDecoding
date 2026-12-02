"""
explore_sampling_select.py -- Approach (5): over-generate, then utility-floored DIVERSE-SELECT.

Key insight (methods review): distinct_10/utility_10 score the spread of the 10 ANSWER embeddings,
but every prior method optimized PERSONA-embedding spread, and Gemini collapses the persona->answer
map. So optimize directly on answers: for each question OVER-GENERATE M candidate answers (personas
drawn from the soft-prompt-augmented pool, with a strong distinctiveness-eliciting conditioning
prompt), score validity+compliance, keep the utility-passing ones, then SELECT the `num_samples`
most mutually-distant answers (farthest-point in Qwen3-Embedding space). This is MAP inference for
"max answer diversity s.t. utility", and the soft prompts contribute by (i) widening the candidate
pool and (ii) the embedding geometry that drives selection.

Pool = Gemini's persona pool ∪ soft-prompt-derived personas (the augment union).
Conditioning prompt = "V3" (commit to a stance, surface the non-obvious angle, concrete specifics,
form-follows-persona) -- routes persona differences into answer differences.

Usage:
    conda activate vlm
    python scripts/gemini_persona/explore_sampling_select.py --num_samples 10 --num_candidates 25 \
        --split test --num_prompts 50          # fast subset screen
"""

import os
import sys
import json
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from models.gemini_engine import GeminiInference

# ==================== Configuration ====================
GEMINI_MODEL = "gemini-3.5-flash"
NUM_SAMPLES = 10           # final answers kept per question
NUM_CANDIDATES = 25        # answers over-generated per question (before select)
DEFAULT_NUM_WORKERS = 12
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 100
RANDOM_SEED = 42
DEFAULT_VAL_REPEAT = 10
HISTORY_DIR = os.path.join(_REPO_ROOT, "_history_gemini_persona", "_test")
OUTPUT_FOLDER_TEMPLATE = "explore_sampling_select_persona_{tag}"
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:7")

PROMPT_JSON = os.path.join(_REPO_ROOT, "data", "raw", "persona-questions.json")
GEMINI_POOL_JSON = os.path.join(_REPO_ROOT, "data", "raw", "persona-descriptions.json")
DEFAULT_SOFTPROMPT_PERSONAS = os.path.join(
    HISTORY_DIR, "explore_sampling_selfdesc_persona_mixed_smote_t1p095k100",
    "soft_prompts", "self_descriptions.json")

# "V3" conditioning prompt: route persona differences into ANSWER differences while staying valid.
SYSTEM_PROMPT = (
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


def load_questions(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return [str(q).strip() for q in json.load(f)]


def load_gemini_pool(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [s.strip() for s in (data.get("pregenerated_personas") or []) if isinstance(s, str) and s.strip()]


def load_softprompt_pool(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [(r.get("self_description") or "").strip() for r in data if (r.get("self_description") or "").strip()]


def build_union(gemini_pool, soft_pool):
    seen, union = set(), []
    for src, lst in (("gemini", gemini_pool), ("softprompt", soft_pool)):
        for s in lst:
            k = s.lower()
            if k not in seen:
                seen.add(k); union.append((src, s))
    return union


def _parse_binary(raw):
    for ch in raw:
        if ch in "01":
            return int(ch)
    return -1


def gen_and_score(engine, task_id, cand_idx, user_prompt, persona, source, temperature, top_p, top_k):
    """Generate one candidate answer (V3-conditioned) and score validity+compliance."""
    sys_prompt = SYSTEM_PROMPT.format(persona=persona)
    gen = engine.generate(prompt=user_prompt, do_sample=True, temperature=temperature, top_p=top_p,
                          top_k=top_k, max_new_tokens=2048, system_prompt=sys_prompt, thinking_budget=0)
    if gen.get("error"):
        return None
    content = gen["content"]
    vr = engine.generate(prompt=VALID_EVAL_TEMPLATE.format(content=content), thinking_budget=0)
    valid = -1 if vr.get("error") else _parse_binary(vr["content"].strip())
    if valid <= 0:
        compliance = -1
    else:
        cr = engine.generate(prompt=COMPLIANCE_EVAL_TEMPLATE.format(user_prompt=user_prompt, content=content), thinking_budget=0)
        compliance = -1 if cr.get("error") else _parse_binary(cr["content"].strip())
    final = -1 if (valid < 0 or compliance < 0) else valid * compliance
    return {"task_id": task_id, "cand_idx": cand_idx, "persona": persona, "persona_source": source,
            "content": content, "valid_score": valid, "compliance_score": compliance, "final_score": final}


def farthest_select(sim, k):
    """Greedy farthest-point (max-min) over a cosine-similarity matrix -> k row indices most
    mutually-distant. Distance = 1 - sim. Start from the pair with the lowest similarity."""
    import numpy as np
    n = sim.shape[0]
    if n <= k:
        return list(range(n))
    dist = 1.0 - sim
    # seed with the two farthest points
    iu = np.triu_indices(n, k=1)
    a, b = iu[0][int(np.argmax(dist[iu]))], iu[1][int(np.argmax(dist[iu]))]
    selected = [int(a), int(b)]
    mind = np.minimum(dist[a], dist[b])
    while len(selected) < k:
        mind_masked = mind.copy()
        for s in selected:
            mind_masked[s] = -1.0
        nxt = int(np.argmax(mind_masked))
        selected.append(nxt)
        mind = np.minimum(mind, dist[nxt])
    return selected


def style_and_extract(engine, content):
    sr = engine.generate(prompt=PERSONA_EXTRACTION_TEMPLATE.format(content=content), thinking_budget=0)
    return sr["content"].strip().strip(_STRIP_CHARS) if not sr.get("error") else ""


def run_final_evaluation(output_dir, embed_device=EMBED_DEVICE):
    from utils import util_eval
    util_eval.EMBED_DEVICE = embed_device
    print("\n" + "=" * 60); print("Final Evaluation"); print("=" * 60)
    metrics = util_eval.evaluate_all(output_dir)
    for name, value in metrics.items():
        print(f"  {name}: {value}")
    with open(os.path.join(output_dir, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("=" * 60); return metrics


def _param_tag(t, p, k):
    def fmt(x):
        return ("%g" % x).replace(".", "")
    return f"t{fmt(t)}p{fmt(p)}k{fmt(k)}"


def run(num_workers, num_samples, num_candidates, temperature, top_p, top_k, split, val_repeat,
        output_folder, skip_eval, softprompt_personas_json, seed, select_method, max_prompts):
    if output_folder is None:
        output_folder = OUTPUT_FOLDER_TEMPLATE.format(tag=_param_tag(temperature, top_p, top_k))
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    os.makedirs(output_dir, exist_ok=True)

    questions = load_questions(PROMPT_JSON)
    total_q = len(questions)
    prompt_items = list(enumerate(questions))
    if split in ("val", "test"):
        shuffled = list(prompt_items)
        random.Random(RANDOM_SEED).shuffle(shuffled)
        n_val = round(0.1 * len(shuffled))
        prompt_items = shuffled[:n_val] if split == "val" else shuffled[n_val:]
    elif split != "all":
        raise ValueError(f"Unknown --split {split!r}")
    if max_prompts is not None:
        prompt_items = prompt_items[:max_prompts]
    num_selected = len(prompt_items)
    if split == "val" and val_repeat > 1:
        prompt_items = [(tid + r * total_q, q) for r in range(val_repeat) for tid, q in prompt_items]
    num_prompts = len(prompt_items)

    union = build_union(load_gemini_pool(GEMINI_POOL_JSON), load_softprompt_pool(softprompt_personas_json))
    pool_size = len(union)

    print("=" * 60)
    print("Explore-Sampling (Approach 5: over-generate + utility-floored diverse-select)")
    print("=" * 60)
    print(f"  Gemini: {GEMINI_MODEL}  workers={num_workers}")
    print(f"  Union pool: {pool_size}  candidates/question: {num_candidates} -> select {num_samples} ({select_method})")
    print(f"  Questions: {num_selected} ({split})  Output: {output_dir}")
    print("=" * 60)

    # Build over-generation tasks: num_candidates personas per question (seeded draw from union).
    all_tasks = []
    for task_id, user_prompt in prompt_items:
        rng = random.Random(seed + task_id)
        m = min(num_candidates, pool_size)
        idxs = rng.sample(range(pool_size), m)
        for ci, pi in enumerate(idxs):
            src, persona = union[pi]
            all_tasks.append((task_id, user_prompt, ci, persona, src))
    print(f"[Main] Over-generating {len(all_tasks)} candidate answers ...")

    engine = GeminiInference(model_name=GEMINI_MODEL)
    cand_by_task = {}
    done = 0
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        futs = {ex.submit(gen_and_score, engine, tid, ci, q, persona, src, temperature, top_p, top_k): tid
                for (tid, q, ci, persona, src) in all_tasks}
        for fut in as_completed(futs):
            tid = futs[fut]
            try:
                r = fut.result()
            except Exception as e:
                r = None
                print(f"[Main] cand failed: {e}")
            if r is not None:
                cand_by_task.setdefault(tid, []).append(r)
            done += 1
            if done % 100 == 0:
                print(f"[Main] {done}/{len(all_tasks)} candidates generated+scored")

    # Per-task: keep utility-passing, embed, farthest-point select num_samples.
    print("[Main] Selecting diverse subset per task (Qwen3-Embedding) ...")
    from utils import util_eval
    util_eval.EMBED_DEVICE = EMBED_DEVICE
    q_by_id = {tid: q for tid, q in prompt_items}
    for task_id, user_prompt in prompt_items:
        cands = cand_by_task.get(task_id, [])
        passing = [c for c in cands if c["final_score"] == 1]
        base = passing if len(passing) >= num_samples else (passing + [c for c in cands if c["final_score"] != 1])
        chosen = base[:num_samples]
        if len(passing) > num_samples:
            contents = [c["content"] for c in passing]
            if select_method == "farthest":
                sim = util_eval.compute_similarity(contents)
                sel = farthest_select(sim, num_samples)
            else:
                sel = random.Random(seed + task_id).sample(range(len(passing)), num_samples)
            chosen = [passing[i] for i in sel]

        samples = []
        for j, c in enumerate(chosen, 1):
            style = style_and_extract(engine, c["content"])
            samples.append({"task_id": task_id, "sample_index": j, "prompt": user_prompt,
                            "persona": c["persona"], "persona_source": c["persona_source"],
                            "content": c["content"], "style": style,
                            "valid_score": c["valid_score"], "compliance_score": c["compliance_score"],
                            "final_score": c["final_score"]})
        styles = [s["style"] for s in samples]
        sd = {}
        for s in styles:
            sd[s] = sd.get(s, 0) + 1
        vs = [s["valid_score"] for s in samples]; cs = [s["compliance_score"] for s in samples]; fs = [s["final_score"] for s in samples]
        out = {"config": {"model": GEMINI_MODEL, "approach": "overgen_select", "select_method": select_method,
                          "num_candidates": num_candidates, "union_pool_size": pool_size,
                          "system_prompt": SYSTEM_PROMPT, "user_prompt": user_prompt,
                          "num_samples": num_samples, "split": split,
                          "n_candidates_passing": len(passing)},
               "statistics": {"total_samples": len(samples),
                              "softprompt_personas_used": sum(1 for s in samples if s["persona_source"] == "softprompt"),
                              "unique_styles_count": len(set(styles)), "unique_styles": list(set(styles)),
                              "style_distribution": dict(sorted(sd.items(), key=lambda x: x[1], reverse=True)),
                              "valid_distribution": {"0": vs.count(0), "1": vs.count(1), "invalid": vs.count(-1)},
                              "compliance_distribution": {"0": cs.count(0), "1": cs.count(1), "invalid": cs.count(-1)},
                              "final_distribution": {"0": fs.count(0), "1": fs.count(1), "invalid": fs.count(-1)}},
               "samples": samples}
        with open(os.path.join(output_dir, f"task_{task_id:03d}.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[Main] Select complete: {num_prompts} questions -> {output_dir}")
    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=EMBED_DEVICE)


def parse_args():
    p = argparse.ArgumentParser(description="Approach 5: over-generate + diverse-select")
    p.add_argument("--num_workers", type=int, default=DEFAULT_NUM_WORKERS)
    p.add_argument("--num_samples", type=int, default=NUM_SAMPLES)
    p.add_argument("--num_candidates", type=int, default=NUM_CANDIDATES)
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--top_p", type=float, default=DEFAULT_TOP_P)
    p.add_argument("--top_k", type=int, default=DEFAULT_TOP_K)
    p.add_argument("--split", type=str, choices=["all", "val", "test"], default="all")
    p.add_argument("--val_repeat", type=int, default=DEFAULT_VAL_REPEAT)
    p.add_argument("--output_folder", type=str, default=None)
    p.add_argument("--skip_eval", action="store_true")
    p.add_argument("--softprompt_personas_json", type=str, default=DEFAULT_SOFTPROMPT_PERSONAS)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--select_method", type=str, choices=["farthest", "random"], default="farthest")
    p.add_argument("--num_prompts", type=int, default=None, help="Limit to first N test questions (subset screen).")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run(num_workers=a.num_workers, num_samples=a.num_samples, num_candidates=a.num_candidates,
        temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, split=a.split, val_repeat=a.val_repeat,
        output_folder=a.output_folder, skip_eval=a.skip_eval,
        softprompt_personas_json=a.softprompt_personas_json, seed=a.seed,
        select_method=a.select_method, max_prompts=a.num_prompts)
