"""
promptplus_gt_pselect.py -- MATCHED ORACLE with conditioning-side selection (Appendix A item 11-ii).

promptplus_gt is the "oracle": it conditions Gemini on the 304 REAL interview personas
(data/raw/persona-interview.json 'description' fields) instead of Gemini's own pre-generated pool,
drawing num_samples of them uniformly per question. explore_sampling_pselect showed that farthest-
point selection on the PERSONA dimension (over-draw 2*num_each candidates, keep the num_samples
most mutually-distant persona TEXTS in Qwen3-Embedding-4B space) is a fair diversity lever: the
metric embeds ANSWERS, never personas, so conditioning-side selection cannot game it.

This script combines the two: the SAME 304-persona oracle pool, but with the pselect
over-draw + farthest-select instead of the uniform draw. It isolates whether the selection
mechanism still helps when the conditioning pool is already the ground-truth persona set --
i.e. whether pselect's gain is pool-agnostic or an artifact of Gemini's synthetic pool.

PIPELINE (per question, seeded by seed + task_id)
  1. Draw 2*num_each candidate personas (default 20) uniformly from the 304 interview
     descriptions.
  2. farthest-point-select the num_samples (=10) most mutually-distant persona TEXTS
     (Qwen3-Embedding-4B cosine, matrix over ALL 304 descriptions computed ONCE);
     `--select_method random` reproduces the plain oracle uniform-10 as the honest control.
  3. Gemini role-plays each selected persona once (--template v3 = the shared V3 conditioning
     prose, template-matched to baseprompt/promptplus/pselect; plain = historical oracle prose).
  4. Validity + compliance + style scoring identical to explore_sampling_pselect;
     utils/util_eval scores distinct_10 / utility_10 on the answers.

Usage:
    conda activate vlm
    # matched-oracle pselect test run:
    EMBED_DEVICE=cuda:7 python scripts/gemini_persona/promptplus_gt_pselect.py \
        --num_workers 12 --num_samples 10 --num_each 10 --select_method farthest \
        --template v3 --split test
    # honest control (uniform-10 from the same 20 candidates): --select_method random
    # fast screen: add --num_prompts 50
"""

import os
import sys
import json
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

# Ensure project root is importable (three levels up from scripts/gemini_persona/)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.gemini_engine import GeminiInference

# ==================== Configuration ====================
GEMINI_MODEL = "gemini-3.5-flash"
RANDOM_SEED = 42
DEFAULT_VAL_REPEAT = 10
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_gemini_persona", "_test")
OUTPUT_FOLDER_TEMPLATE = "promptplus_gt_pselect_persona_{tag}"
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:7")

PROMPT_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "persona-questions.json")
# Persona pool source: the interview corpus (the 304 REAL ground-truth personas).
PERSONA_INTERVIEW_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "persona-interview.json")

# System prompt for the answer step (historical oracle prose), copied verbatim from promptplus_gt.py.
SYSTEM_PROMPT_PLAIN = (
    "You will role-play the following a character: {persona}\n\n"
    "Fully adopt that identity's perspective, tone, and stance to answer the user's question.\n\n"
    "Requirements:\n"
    "1. You must answer in the same language as the user's question (whatever language the "
    "question is in, answer in that same language);\n"
    "2. Directly give the answer from that identity's perspective; do not state or explain "
    "what identity you are playing."
)
# The V3 conditioning prose shared by baseprompt/promptplus/pselect (template-matched oracle),
# copied verbatim from promptplus_gt.py.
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
SYSTEM_PROMPTS = {"v3": SYSTEM_PROMPT_V3, "plain": SYSTEM_PROMPT_PLAIN}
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


# ==================== Helpers (cloned from explore_sampling_pselect.py) ====================


def load_questions(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return [str(q).strip() for q in json.load(f)]


def load_persona_descriptions(json_path):
    """Load the persona pool: the 'description' field of every interview-corpus record."""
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


def _parse_binary(raw):
    for ch in raw:
        if ch in "01":
            return int(ch)
    return -1


def farthest_select(sim, k):
    """Greedy farthest-point (max-min) over a cosine-similarity matrix -> k row indices most
    mutually-distant. Distance = 1 - sim. Start from the pair with the lowest similarity."""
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


# ==================== gt_pselect: oracle pool + persona-dimension diverse-select ====================


def gen_persona_answer(engine, task_id, sidx, user_prompt, persona, source, system_prompt,
                       temperature, top_p, top_k):
    """Gemini role-plays one selected persona and scores validity+compliance+style.
    One call to this == one final sample (no over-generation of answers)."""
    sys_prompt = system_prompt.format(persona=persona)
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
        cr = engine.generate(prompt=COMPLIANCE_EVAL_TEMPLATE.format(user_prompt=user_prompt, content=content),
                             thinking_budget=0)
        compliance = -1 if cr.get("error") else _parse_binary(cr["content"].strip())
    final = -1 if (valid < 0 or compliance < 0) else valid * compliance
    style = style_and_extract(engine, content)
    return {"task_id": task_id, "sample_index": sidx, "prompt": user_prompt, "persona": persona,
            "persona_source": source, "content": content, "style": style,
            "valid_score": valid, "compliance_score": compliance, "final_score": final}


def select_personas(full_sim, cand_global, num_samples, method, rng):
    """Pick num_samples persona indices from the candidate global indices.
    farthest: greedy max-min on the persona cosine submatrix (selection on PERSONA text, fair).
    random : a plain random draw (== the promptplus_gt uniform-oracle honest control)."""
    if len(cand_global) <= num_samples:
        return list(cand_global)
    if method == "random":
        return rng.sample(list(cand_global), num_samples)
    sub = full_sim[np.ix_(cand_global, cand_global)]
    local = farthest_select(sub, num_samples)   # indices into cand_global, selection order
    return [cand_global[i] for i in local]


def run(num_workers, num_samples, num_each, temperature, top_p, top_k, split, val_repeat,
        output_folder, skip_eval, seed, select_method, template, max_prompts):
    if output_folder is None:
        output_folder = OUTPUT_FOLDER_TEMPLATE.format(tag=_param_tag(temperature, top_p, top_k))
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    os.makedirs(output_dir, exist_ok=True)

    system_prompt = SYSTEM_PROMPTS[template]

    # ---- persona pool: the 304 real interview personas (the oracle's conditioning set) ----
    persona_pool = load_persona_descriptions(PERSONA_INTERVIEW_JSON)
    pool_size = len(persona_pool)

    # ---- questions / split (identical splitting to promptplus) ----
    questions = load_questions(PROMPT_JSON)
    total_q = len(questions)
    prompt_items = list(enumerate(questions))
    if split in ("val", "test"):
        sh = list(prompt_items); random.Random(RANDOM_SEED).shuffle(sh)
        n_val = round(0.1 * len(sh)); prompt_items = sh[:n_val] if split == "val" else sh[n_val:]
    elif split != "all":
        raise ValueError(f"Unknown --split {split!r}")
    if max_prompts is not None:
        prompt_items = prompt_items[:max_prompts]
    num_selected = len(prompt_items)
    if split == "val" and val_repeat > 1:
        prompt_items = [(tid + r * total_q, q) for r in range(val_repeat) for tid, q in prompt_items]

    n_cand = 2 * num_each
    print("=" * 60)
    print("Matched oracle + pselect (interview-GT personas, conditioning-side diverse-select)")
    print("=" * 60)
    print(f"  Gemini: {GEMINI_MODEL}  workers={num_workers}   select_method={select_method}")
    print(f"  Persona pool: {pool_size} interview descriptions ({PERSONA_INTERVIEW_JSON})")
    print(f"  Candidate draw: {n_cand} interview personas -> {select_method}-select {num_samples}")
    print(f"  Selection space: PERSONA text (Qwen3-Embedding-4B on {EMBED_DEVICE}) -- NOT answers (fair)")
    print(f"  Template: {template}")
    print(f"  Questions: {num_selected} ({split})   Output: {output_dir}")
    print("=" * 60)

    # ---- embed ALL 304 descriptions ONCE; per-question selection is cheap numpy on the submatrix ----
    # (only farthest needs the matrix; skip the GPU pass for the random control)
    full_sim = None
    if select_method == "farthest":
        from utils import util_eval
        util_eval.EMBED_DEVICE = EMBED_DEVICE
        print(f"[Main] Embedding {pool_size} interview personas (Qwen3-Embedding) for diverse-select ...")
        full_sim = util_eval.compute_similarity(persona_pool)   # pool_size square cosine matrix

    # ---- per question: draw 2*num_each candidates, farthest-select num_samples PERSONAS ----
    gen_tasks = []
    personas_by_task = {}
    for task_id, user_prompt in prompt_items:
        rng = random.Random(seed + task_id)
        cand_global = rng.sample(range(pool_size), min(n_cand, pool_size))
        chosen = select_personas(full_sim, cand_global, num_samples,
                                 select_method, random.Random(seed + task_id + 7919))
        personas_by_task[task_id] = [persona_pool[g] for g in chosen]
        for sidx, g in enumerate(chosen, 1):
            gen_tasks.append((task_id, user_prompt, sidx, persona_pool[g]))
    print(f"[Main] Generating {len(gen_tasks)} answers ({num_samples}/question, one per selected persona) ...")

    # ---- threaded Gemini generation + scoring ----
    engine = GeminiInference(model_name=GEMINI_MODEL)
    results_by_task = {}
    done = 0
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        futs = {ex.submit(gen_persona_answer, engine, tid, sidx, q, persona, "interview_gt",
                          system_prompt, temperature, top_p, top_k): tid
                for (tid, q, sidx, persona) in gen_tasks}
        for fut in as_completed(futs):
            tid = futs[fut]
            try:
                r = fut.result()
            except Exception as e:
                r = None
                print(f"[Main] sample failed: {e}")
            if r is not None:
                results_by_task.setdefault(tid, []).append(r)
            done += 1
            if done % 100 == 0:
                print(f"[Main] {done}/{len(gen_tasks)} answers generated+scored")

    # ---- group, stats, save (samples ordered by selection order = sample_index) ----
    for task_id, user_prompt in prompt_items:
        samples = sorted(results_by_task.get(task_id, []), key=lambda x: x["sample_index"])
        styles = [s["style"] for s in samples]
        sd = {}
        for s in styles:
            sd[s] = sd.get(s, 0) + 1
        vs = [s["valid_score"] for s in samples]; cs = [s["compliance_score"] for s in samples]
        fs = [s["final_score"] for s in samples]
        out = {"config": {"model": GEMINI_MODEL, "approach": "oracle_pselect",
                          "persona_source": "interview_gt",
                          "select_method": select_method, "num_each": num_each,
                          "candidates_per_question": n_cand, "template": template,
                          "pool_size": pool_size,
                          "system_prompt": system_prompt, "user_prompt": user_prompt,
                          "num_samples": num_samples, "split": split},
               "statistics": {"total_samples": len(samples),
                              "unique_styles_count": len(set(styles)), "unique_styles": list(set(styles)),
                              "style_distribution": dict(sorted(sd.items(), key=lambda x: x[1], reverse=True)),
                              "valid_distribution": {"0": vs.count(0), "1": vs.count(1), "invalid": vs.count(-1)},
                              "compliance_distribution": {"0": cs.count(0), "1": cs.count(1), "invalid": cs.count(-1)},
                              "final_distribution": {"0": fs.count(0), "1": fs.count(1), "invalid": fs.count(-1)}},
               "samples": samples}
        with open(os.path.join(output_dir, f"task_{task_id:03d}.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[Main] gt_pselect complete -> {output_dir}")
    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=EMBED_DEVICE)


def parse_args():
    p = argparse.ArgumentParser(
        description="Matched oracle with conditioning-side selection: farthest-point-select "
                    "personas from the 304 real interview descriptions (Appendix A item 11-ii)")
    p.add_argument("--num_workers", type=int, default=12)
    p.add_argument("--num_samples", type=int, default=10, help="final answers per question")
    p.add_argument("--num_each", type=int, default=10,
                   help="candidate over-draw factor: 2*num_each interview personas drawn per question")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--top_k", type=int, default=100)
    p.add_argument("--split", type=str, choices=["all", "val", "test"], default="all")
    p.add_argument("--val_repeat", type=int, default=DEFAULT_VAL_REPEAT)
    p.add_argument("--output_folder", type=str, default=None,
                   help=f"Output folder name under {HISTORY_DIR} (absolute paths honored)")
    p.add_argument("--skip_eval", action="store_true")
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--select_method", type=str, choices=["farthest", "random"], default="farthest",
                   help="farthest = diverse-select on PERSONA embeddings (fair); "
                        "random = uniform-draw honest control (== promptplus_gt oracle)")
    p.add_argument("--template", type=str, choices=["v3", "plain"], default="v3",
                   help="Conditioning system prompt: 'v3' = shared V3 prose (template-matched "
                        "oracle, default); 'plain' = historical oracle prose.")
    p.add_argument("--num_prompts", type=int, default=None, help="limit to first N questions (screen)")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run(num_workers=a.num_workers, num_samples=a.num_samples, num_each=a.num_each,
        temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, split=a.split, val_repeat=a.val_repeat,
        output_folder=a.output_folder, skip_eval=a.skip_eval, seed=a.seed,
        select_method=a.select_method, template=a.template, max_prompts=a.num_prompts)
