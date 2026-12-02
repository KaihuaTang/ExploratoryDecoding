"""Paper defaults and reproducible commands are listed in the repository README.
The notes and explicit overrides below describe earlier experiments.

explore_sampling_pselect.py -- FAIR persona-dimension over-generate + diverse-select.

Self-contained: the templates and helpers it once imported from explore_sampling_select.py are inlined
below (that file -- and explore_sampling_select_hybrid.py -- were the metric-gaming answer-select methods
and have been removed; their results live in experiments/20260626_* and 20260627_* logs).

WHY (the unfairness this method fixes)
  The old explore_sampling_select / explore_sampling_select_hybrid over-generated ANSWERS and
  farthest-point-selected the num_samples most mutually-distant ones in Qwen3-Embedding-4B space -- the
  SAME embedder distinct_k / utility_k score. That is circular: it optimises the exact scored quantity
  (the spread of the 10 ANSWER embeddings). The de-bias quantified it: ~90% of "select beats promptplus"
  is selecting on the eval embedder, not more diverse generation (over-gen + RANDOM-select = 3.52 ~=
  promptplus 3.30; over-gen + FARTHEST-select = 5.32).

THE FIX (move the over-generate+select to the PERSONA dimension, which the metric never sees)
  The metric embeds ANSWERS, never personas, and Gemini collapses the persona->answer map (a strong
  persona difference becomes only a weak answer difference). So selecting diverse PERSONAS cannot
  directly inflate the answer-diversity metric the way answer-space selection does -- it is a
  legitimate diversification of the *conditioning*, exactly what promptplus / augment already do,
  only with farthest-point selection instead of a random draw.

PIPELINE (per question, seeded by task_id)
  1. Draw num_each personas from Gemini's own pool (data/raw/persona-descriptions.json -- promptplus's
     pool) AND num_each personas from the soft-prompt pool (selfdesc self-descriptions decoded by
     Qwen3 from sampled soft prompts). Default num_each = num_samples, so 10 + 10 = 20 candidates.
  2. Embed the 20 candidate PERSONAS with Qwen3-Embedding-4B and farthest-point-select the
     num_samples (=10) most mutually-distant PERSONAS. Selection is on persona TEXT, not on answers.
  3. Gemini role-plays each selected persona once (V3 conditioning prompt) -> exactly num_samples
     answers. Score validity + compliance like promptplus. No answer-level diversity filtering.
  4. utils/util_eval scores distinct_10 / utility_10 on the 10 answers.

So the diversity lever acts only on what is fed to Gemini (fair), never on the scored answers.
It is the augment union pool (Gemini personas U soft-prompt personas) with random-10 replaced by
farthest-point-10 in persona-embedding space. `--select_method random` reproduces the augment
random-10 control for an honest delta.

Usage:
    conda activate vlm
    # fair full-test run (num_samples=10, 10 Gemini + 10 soft personas -> select 10):
    EMBED_DEVICE=cuda:7 python scripts/gemini_persona/explore_sampling_pselect.py \
        --num_workers 12 --num_samples 10 --num_each 10 --select_method farthest --split test \
        --output_folder explore_sampling_pselect_persona_t1p095k100
    # honest control (random-10 from the same 20 = augment): --select_method random
    # single-source ablation: --persona_source {gemini,softprompt}
    # fast screen: add --num_prompts 50
"""

import os
import sys
import json
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from models.chatgpt_engine import ChatGPTFallbackInference
from models.gemini_engine import GeminiInference

from models.paper_config import load_seed_pool
from models.paper_prompts import CONDITIONED_PROMPTS
from scripts.exploration import draw_concepts, record_run_settings, surrogate_path

# ==================== Configuration ====================
GEMINI_MODEL = "gpt-5.4"
RANDOM_SEED = 42
HISTORY_DIR = os.path.join(_REPO_ROOT, "_history_chatgpt_persona", "_test")
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:0")

PROMPT_JSON = os.path.join(_REPO_ROOT, "data", "raw", "persona-questions.json")
GEMINI_POOL_JSON = os.path.join(_REPO_ROOT, "data", "raw", "persona-descriptions.json")
DEFAULT_SOFTPROMPT_PERSONAS = surrogate_path(_REPO_ROOT, "persona")

# "V3" conditioning prompt: route persona differences into ANSWER differences while staying valid.
SYSTEM_PROMPT = CONDITIONED_PROMPTS["persona"]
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


# ==================== Inlined helpers (formerly shared with explore_sampling_select.py) ====================


def load_questions(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return [str(q).strip() for q in json.load(f)]


def load_gemini_pool(json_path):
    """Gemini's pre-generated persona pool (== promptplus's pool)."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [s.strip() for s in (data.get("pregenerated_personas") or []) if isinstance(s, str) and s.strip()]


def load_softprompt_pool(json_path):
    """Soft-prompt self-descriptions decoded by Qwen3 from sampled style soft prompts (selfdesc).
    Returns [] when the pool file is absent/empty. The ChatGPT API pipeline has no local
    soft-prompt training, so this file may not exist; persona_source='gemini' (the fair config,
    matching poster/design's style_source='gemini') runs against the pregenerated pool only.
    This guard mirrors the poster/design siblings' load_softprompt_pool."""
    if not json_path or not os.path.isfile(json_path) or os.path.getsize(json_path) == 0:
        return []
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [(r.get("self_description") or "").strip() for r in data if (r.get("self_description") or "").strip()]


def farthest_select(sim, k):
    """Greedy farthest-point (max-min) over a cosine-similarity matrix -> k row indices most
    mutually-distant. Distance = 1 - sim. Start from the pair with the lowest similarity."""
    n = sim.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"Cannot select {k} concepts from {n}.")
    if n == 1:
        return [0]
    dist = 1.0 - sim
    # seed with the two farthest points
    iu = np.triu_indices(n, k=1)
    a, b = iu[0][int(np.argmax(dist[iu]))], iu[1][int(np.argmax(dist[iu]))]
    if k == 1:
        return [int(a)]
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


def _parse_binary(raw):
    label = raw.strip()
    return int(label) if label in ("0", "1") else -1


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


# ==================== pselect: persona-dimension over-generate + diverse-select ====================


def gen_persona_answer(gen_engine, judge_engine, task_id, sidx, user_prompt, persona, source,
                       temperature, top_p, top_k):
    """Role-play one selected persona (V3) and score validity+compliance+style.
    One call to this == one final sample (no over-generation of answers).

    gen_engine (the model under test) produces the candidate answer conditioned on the selected
    persona; judge_engine (pinned) scores validity/compliance and extracts the style proxy."""
    sys_prompt = SYSTEM_PROMPT.format(persona=persona)
    # Answer generation conditioned on the selected persona. [GENERATION model]
    gen = gen_engine.generate(prompt=user_prompt, do_sample=True, temperature=temperature, top_p=top_p,
                              top_k=top_k, max_new_tokens=2048, system_prompt=sys_prompt, thinking_budget=0)
    if gen.get("error"):
        return None
    content = gen["content"]
    # Validity + compliance scoring and style extraction all measure an already-produced answer. [JUDGE model]
    vr = judge_engine.generate(prompt=VALID_EVAL_TEMPLATE.format(content=content), thinking_budget=0)
    valid = -1 if vr.get("error") else _parse_binary(vr["content"].strip())
    if valid <= 0:
        compliance = -1
    else:
        cr = judge_engine.generate(prompt=COMPLIANCE_EVAL_TEMPLATE.format(user_prompt=user_prompt, content=content),
                                   thinking_budget=0)
        compliance = -1 if cr.get("error") else _parse_binary(cr["content"].strip())
    final = 0 if valid == 0 else (-1 if compliance < 0 else valid * compliance)
    style = style_and_extract(judge_engine, content)
    return {"task_id": task_id, "sample_index": sidx, "prompt": user_prompt, "persona": persona,
            "persona_source": source, "content": content, "style": style,
            "valid_score": valid, "compliance_score": compliance, "final_score": final}


def select_personas(full_sim, cand_global, num_samples, method, rng):
    """Pick num_samples persona indices from the candidate global indices.
    farthest: greedy max-min on the persona cosine submatrix (selection on PERSONA text, fair).
    random : a plain random draw (the augment-style honest control)."""
    if method == "random":
        return rng.sample(list(cand_global), num_samples)
    sub = full_sim[np.ix_(cand_global, cand_global)]
    local = farthest_select(sub, num_samples)   # indices into cand_global, selection order
    return [cand_global[i] for i in local]


def run(num_workers, num_samples, num_each, temperature, top_p, top_k, split, val_repeat,
        output_folder, skip_eval, softprompt_personas_json, seed, select_method, max_prompts,
        persona_source="mixed", model=GEMINI_MODEL, judge_model="gemini-3.5-flash"):
    if num_each is None:
        num_each = num_samples
    run_settings = dict(locals())
    if output_folder is None:
        src_tag = "" if persona_source == "mixed" else f"{persona_source}_"
        output_folder = f"paper_{split}_exp_enhance_{src_tag}persona_{_param_tag(temperature, top_p, top_k)}"
    output_dir = os.path.join(HISTORY_DIR, output_folder)

    # ---- persona pools: Gemini's own (promptplus pool) + soft-prompt self-descriptions ----
    gemini_pool = load_seed_pool("persona")
    soft_pool = [] if persona_source == "gemini" else load_softprompt_pool(softprompt_personas_json)
    n_gem, n_soft = len(gemini_pool), len(soft_pool)
    draw_concepts(random.Random(seed), persona_source, n_gem, n_soft, num_each, num_samples)
    run_settings["seed_pool"] = gemini_pool
    run_settings["surrogates"] = soft_pool
    run_settings["generation_model"] = model
    record_run_settings(output_dir, run_settings)
    all_personas = ([(p, "gemini") for p in gemini_pool] + [(p, "softprompt") for p in soft_pool])
    persona_texts = [p for p, _ in all_personas]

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

    print("=" * 60)
    print("Explore-Sampling (pselect: over-generate + diverse-select on the PERSONA dimension)")
    print("=" * 60)
    print(f"  Generation: {model}  Judge (pinned): {judge_model}  workers={num_workers}   select_method={select_method}")
    print(f"  Persona pools: {n_gem} Gemini + {n_soft} soft-prompt   persona_source={persona_source}")
    _draw = {"gemini": f"{2*num_each} Gemini", "softprompt": f"{2*num_each} soft-prompt"}.get(
        persona_source, f"{num_each} Gemini + {num_each} soft-prompt")
    print(f"  Candidate draw: {_draw} ({2*num_each}) -> farthest-select {num_samples}")
    print(f"  Selection space: PERSONA text (Qwen3-Embedding-4B on {EMBED_DEVICE}) -- NOT answers (fair)")
    print(f"  Questions: {num_selected} ({split})   Output: {output_dir}")
    print("=" * 60)

    # ---- embed all personas ONCE; per-question selection is cheap numpy on the submatrix ----
    # (only farthest needs the matrix; skip the GPU pass for the random control)
    full_sim = None
    if select_method == "farthest":
        from utils import util_eval
        util_eval.EMBED_DEVICE = EMBED_DEVICE
        print(f"[Main] Embedding {len(persona_texts)} personas (Qwen3-Embedding) for diverse-select ...")
        full_sim = util_eval.compute_similarity(persona_texts)   # (n_gem+n_soft) square cosine matrix

    # ---- per question: draw 2*num_each candidates, farthest-select num_samples PERSONAS ----
    # persona_source controls the composition of the (constant-size) candidate pool:
    #   mixed      -> num_each Gemini + num_each soft-prompt  (the default hybrid)
    #   gemini     -> 2*num_each Gemini personas only
    #   softprompt -> 2*num_each soft-prompt personas only
    n_cand = 2 * num_each
    gen_tasks = []
    sel_sources_by_task = {}
    for task_id, user_prompt in prompt_items:
        rng = random.Random(seed + task_id)
        cand_global = draw_concepts(rng, persona_source, n_gem, n_soft, num_each, num_samples)
        chosen = select_personas(full_sim, cand_global, num_samples,
                                 select_method, random.Random(seed + task_id + 7919))
        sel_sources_by_task[task_id] = [all_personas[g][1] for g in chosen]
        for sidx, g in enumerate(chosen, 1):
            persona, source = all_personas[g]
            gen_tasks.append((task_id, user_prompt, sidx, persona, source))
    print(f"[Main] Generating {len(gen_tasks)} answers ({num_samples}/question, one per selected persona) ...")

    # ---- threaded generation + scoring ----
    # Generation engine = model under test; judge engine = pinned scorer. Reuse one object when
    # the two names coincide to save connections.
    gen_engine = ChatGPTFallbackInference(model_name=model)
    judge_engine = GeminiInference(model_name=judge_model)
    results_by_task = {}
    done = 0
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        futs = {ex.submit(gen_persona_answer, gen_engine, judge_engine, tid, sidx, q, persona, src,
                          temperature, top_p, top_k): tid
                for (tid, q, sidx, persona, src) in gen_tasks}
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
        if len(samples) != num_samples:
            raise RuntimeError(f"Task {task_id} produced {len(samples)}/{num_samples} samples.")
        styles = [s["style"] for s in samples]
        sd = {}
        for s in styles:
            sd[s] = sd.get(s, 0) + 1
        vs = [s["valid_score"] for s in samples]; cs = [s["compliance_score"] for s in samples]
        fs = [s["final_score"] for s in samples]
        out = {"config": {"model": model, "judge_model": judge_model, "approach": "persona_overgen_select",
                          "select_method": select_method, "persona_source": persona_source,
                          "num_each": num_each,
                          "candidates_per_question": 2 * num_each, "selection_space": "persona_text",
                          "gemini_pool_size": n_gem, "softprompt_pool_size": n_soft,
                          "system_prompt": SYSTEM_PROMPT, "user_prompt": user_prompt,
                          "num_samples": num_samples, "split": split},
               "statistics": {"total_samples": len(samples),
                              "softprompt_personas_used": sum(1 for s in samples if s["persona_source"] == "softprompt"),
                              "gemini_personas_used": sum(1 for s in samples if s["persona_source"] == "gemini"),
                              "unique_styles_count": len(set(styles)), "unique_styles": list(set(styles)),
                              "style_distribution": dict(sorted(sd.items(), key=lambda x: x[1], reverse=True)),
                              "valid_distribution": {"0": vs.count(0), "1": vs.count(1), "invalid": vs.count(-1)},
                              "compliance_distribution": {"0": cs.count(0), "1": cs.count(1), "invalid": cs.count(-1)},
                              "final_distribution": {"0": fs.count(0), "1": fs.count(1), "invalid": fs.count(-1)}},
               "samples": samples}
        with open(os.path.join(output_dir, f"task_{task_id:03d}.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    n_soft_sel = sum(v.count("softprompt") for v in sel_sources_by_task.values())
    n_sel_total = sum(len(v) for v in sel_sources_by_task.values())
    print(f"[Main] pselect complete -> {output_dir}")
    print(f"[Main] soft-prompt personas chosen by selection: {n_soft_sel}/{n_sel_total} "
          f"({100.0 * n_soft_sel / max(n_sel_total, 1):.0f}%)")
    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=EMBED_DEVICE)


def parse_args():
    p = argparse.ArgumentParser(description="Fair persona-dimension over-generate + diverse-select")
    p.add_argument("--model", type=str, default=GEMINI_MODEL,
                   help=f"Generation model under test (default: {GEMINI_MODEL})")
    p.add_argument("--judge_model", type=str, default="gemini-3.5-flash",
                   help="Gemini model used for validity and compliance (default: gemini-3.5-flash).")
    p.add_argument("--num_workers", type=int, default=12)
    p.add_argument("--num_samples", type=int, default=10, help="Outputs per task (default: 10).")
    p.add_argument("--num_each", type=int, default=None,
                   help="Candidates per source in the mixed pool (default: the --num_samples budget).")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--top_k", type=int, default=100)
    p.add_argument("--split", type=str, choices=["all", "val", "test"], default="test")
    p.add_argument("--val_repeat", type=int, default=10)
    p.add_argument("--output_folder", type=str, default=None)
    p.add_argument("--skip_eval", action="store_true")
    p.add_argument("--softprompt_personas_json", type=str, default=DEFAULT_SOFTPROMPT_PERSONAS,
                   help="Greedy Qwen3 persona-surrogate JSON (default: task surrogate_pool/soft_prompts/self_descriptions.json).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--select_method", type=str, choices=["farthest", "random"], default="farthest",
                   help="farthest = diverse-select on PERSONA embeddings (fair); random = augment control")
    p.add_argument("--persona_source", type=str, choices=["mixed", "gemini", "softprompt"], default="mixed",
                   help="candidate-pool composition (constant 2*num_each): mixed = num_each from each pool; "
                        "gemini = 2*num_each Gemini personas; softprompt = 2*num_each soft-prompt personas")
    p.add_argument("--num_prompts", type=int, default=None, help="Limit the number of distinct prompts drawn from the selected split.")
    p.epilog = ("Paper defaults: test split (10% validation / 90% test), 10 validation repeats, seed 42, "
                "10 outputs, temperature 1.0, top-p 0.95, top-k 100, and native selection order. "
                "Qwen3-Embedding-4B uses EMBED_DEVICE (default: cuda:0). "
                "Gemini-3.5-Flash judges validity and compliance even with --skip_eval. GPT generation uses Azure; the endpoint does not expose top-k.")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run(num_workers=a.num_workers, num_samples=a.num_samples, num_each=a.num_each,
        temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, split=a.split, val_repeat=a.val_repeat,
        output_folder=a.output_folder, skip_eval=a.skip_eval,
        softprompt_personas_json=a.softprompt_personas_json, seed=a.seed,
        select_method=a.select_method, max_prompts=a.num_prompts, persona_source=a.persona_source,
        model=a.model, judge_model=a.judge_model)
