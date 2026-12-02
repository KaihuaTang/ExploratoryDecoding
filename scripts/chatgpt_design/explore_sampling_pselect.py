"""Paper defaults and reproducible commands are listed in the repository README.
The notes and explicit overrides below describe earlier experiments.

explore_sampling_pselect.py -- FAIR style-dimension over-generate + diverse-select (design / product-design proposals).

Gemini-API pselect for the design domain: the structure (Gemini engine, threaded generation,
style-dimension over-generate + farthest-select machinery, output schema) follows the
scripts/gemini_persona/explore_sampling_pselect.py lineage
  persona  -> design STYLE      question -> design request      answer -> design proposal,
while the task data and every prompt template are taken from
scripts/qwen3_design/explore_sampling_pselect.py (the design-data pipeline).

WHY (the unfairness this method avoids)
  The eval metric (utils/util_eval) embeds the design PROPOSAL with Qwen3-Embedding-4B and scores
  distinct_k / utility_k on those `num_samples` proposal embeddings. Over-generating PROPOSALS and
  then farthest-point-selecting the most mutually-distant proposals in that SAME embedder space
  would be circular -- it optimises the exact scored quantity (the spread of the scored proposal
  embeddings). (The persona experiments quantified this: over-gen + farthest-select on the eval
  embedder is metric-gaming; the honest gain comes from selecting on the *conditioning*, not the
  answer.)

THE FIX (move the over-generate + select to the STYLE dimension, which the metric never sees)
  The metric embeds the PROPOSAL, never styles, and Gemini collapses the style->proposal map (a
  strong style difference becomes only a weaker proposal difference). So selecting diverse STYLES
  cannot directly inflate the proposal-diversity metric the way proposal-space selection does -- it
  is a legitimate diversification of the *conditioning*, exactly what promptplus already does, only
  with farthest-point selection instead of a random draw.

PIPELINE (per request, seeded by task_id)
  1. Draw 2*num_each candidate STYLES. Default source = the Gemini global style pool
     (data/raw/design_creative_prompts_styles.json -- the SAME pool promptplus draws from).
     An optional soft-prompt style pool (--softprompt_styles_json) can be mixed in for parity with
     the persona version; the design pipeline has none by default, so style_source defaults to
     "gemini".
  2. Embed the candidate STYLES with Qwen3-Embedding-4B and farthest-point-select the num_samples
     (=10) most mutually-distant STYLES. Selection is on style TEXT, not on the design proposal.
  3. Gemini writes one design proposal per selected style with the SAME PROMPT_TEMPLATE promptplus
     uses (style + request in a single user prompt, NO system prompt) -> exactly num_samples copies.
     Score validity + compliance like promptplus. No proposal-level diversity filtering.
  4. utils/util_eval scores distinct_<k> / utility_<k> on the num_samples copies.

So the only difference from promptplus is the style draw: random -> farthest-point in style-embedding
space. `--select_method random` reproduces the promptplus-style random control for an honest delta.

Usage:
    conda activate vlm
    # fair full-test run (num_samples=10, 20 Gemini styles -> farthest-select 10):
    EMBED_DEVICE=cuda:7 python scripts/gemini_design/explore_sampling_pselect.py \
        --num_workers 12 --num_samples 10 --num_each 10 --select_method farthest --split test \
        --output_folder explore_sampling_pselect_style_t1p095k100
    # honest control (random-10 from the same 20 candidates = promptplus draw): --select_method random
    # bigger candidate pool (the diversity lever): --num_each 25  (-> 50 candidates -> select 10)
    # fast screen: add --num_prompts 20
"""

import os
import sys
import json
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

# This file lives at scripts/gemini_design/, two levels below the repo root. Put the repo root on
# sys.path so `import models` / `import utils` resolve.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.chatgpt_engine import ChatGPTFallbackInference
from models.gemini_engine import GeminiInference

from models.paper_config import load_seed_pool
from models.paper_prompts import CONDITIONED_PROMPTS
from scripts.exploration import draw_concepts, record_run_settings, surrogate_path

# ==================== Configuration ====================
MODEL_NAME = "gpt-5.4"
RANDOM_SEED = 42
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_chatgpt_design", "_test")
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:0")

# Design requests (design_creative_prompts.json, field "rewritten_request") -- identical source/split to promptplus.
PROMPT_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "design_creative_prompts_full.json")
# Gemini's pre-generated global design-style pool (== promptplus's pool).
STYLE_POOL_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "design_creative_prompts_styles.json")
# Prefix length for optional smaller seed-bank ablations.
STYLE_POOL_LIMIT = 100
# Shared Qwen3-8B textual surrogate bank.
DEFAULT_SOFTPROMPT_STYLES = surrogate_path(_PROJECT_ROOT, "design")

# Copy-writing prompt: kept VERBATIM from promptplus.py / baseprompt.py so pselect differs from
# promptplus ONLY in how the conditioning style is sourced (farthest-select vs random draw).
PROMPT_TEMPLATE = CONDITIONED_PROMPTS["design"]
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


# ==================== Pools / questions ====================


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


def load_gemini_pool(json_path):
    """Gemini's pre-generated global design-style pool (== promptplus's pool)."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [s.strip() for s in (data.get("pregenerated_styles") or [])
            if isinstance(s, str) and s.strip()]


def load_softprompt_pool(json_path):
    """Optional soft-prompt style pool. Accepts either the {"pregenerated_styles": [...]} schema or
    a list of records carrying a "self_description"/"style" field. Returns [] when unavailable."""
    if not json_path or not os.path.isfile(json_path) or os.path.getsize(json_path) == 0:
        return []
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return [s.strip() for s in (data.get("pregenerated_styles") or [])
                if isinstance(s, str) and s.strip()]
    if isinstance(data, list):
        out = []
        for r in data:
            if isinstance(r, str):
                s = r.strip()
            elif isinstance(r, dict):
                s = (r.get("self_description") or r.get("style") or "").strip()
            else:
                s = ""
            if s:
                out.append(s)
        return out
    return []


def farthest_select(sim, k):
    """Greedy farthest-point (max-min) over a cosine-similarity matrix -> k row indices most
    mutually-distant. Distance = 1 - sim. Start from the pair with the lowest similarity."""
    n = sim.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"Cannot select {k} concepts from {n}.")
    if n == 1:
        return [0]
    dist = 1.0 - sim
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
    """Re-analyze the style FROM the design proposal (the pre-assigned style is intentionally NOT
    leaked here, exactly as in promptplus / baseprompt)."""
    sr = engine.generate(prompt=STYLE_EXTRACTION_TEMPLATE.format(content=content), thinking_budget=0)
    return sr["content"].strip().strip(_STRIP_CHARS) if not sr.get("error") else ""


def run_final_evaluation(output_dir, embed_device=EMBED_DEVICE):
    from utils import util_eval
    util_eval.EMBED_DEVICE = embed_device
    print("\n" + "=" * 60)
    print("Final Evaluation (utils/util_eval.py)")
    print("=" * 60)
    metrics = util_eval.evaluate_all(output_dir)
    for name, value in metrics.items():
        print(f"  {name}: {value}")
    with open(os.path.join(output_dir, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("=" * 60)
    return metrics


def _param_tag(t, p, k):
    def fmt(x):
        return ("%g" % x).replace(".", "")
    return f"t{fmt(t)}p{fmt(p)}k{fmt(k)}"


# ==================== pselect: style-dimension over-generate + diverse-select ====================


def gen_style_copy(gen_engine, judge_engine, task_id, sidx, user_prompt, style, source, temperature, top_p, top_k):
    """Write one design proposal for the SELECTED style (promptplus's copy step) and score it.
    One call to this == one final sample (no over-generation of proposals).

    gen_engine (the model under test) writes the candidate design proposal conditioned on the
    selected style; judge_engine (pinned) scores validity/compliance and extracts the style proxy."""
    gen_prompt = PROMPT_TEMPLATE.format(style=style, user_prompt=user_prompt)
    # Design-proposal generation conditioned on the selected style. [GENERATION model]
    gen = gen_engine.generate(prompt=gen_prompt, do_sample=True, temperature=temperature, top_p=top_p,
                              top_k=top_k, max_new_tokens=8192, thinking_budget=0)
    # ^ v2 2026-07-13: 2048 truncated ~50% of gpt-5.4 proposals mid-sentence (finish_reason=length;
    #   ~4k tokens needed) -> valid judge correctly failed them -> final_ratio ~48%, hardcut
    #   utility <1. 8192 = measured need + headroom. (Prompts/scoring/sampling unchanged.)
    if gen.get("error"):
        return None
    content = gen["content"]
    # Validity + compliance scoring and style extraction all measure an already-produced proposal. [JUDGE model]
    vr = judge_engine.generate(prompt=VALID_EVAL_TEMPLATE.format(content=content), thinking_budget=0)
    valid = -1 if vr.get("error") else _parse_binary(vr["content"].strip())
    if valid <= 0:
        compliance = -1
    else:
        cr = judge_engine.generate(prompt=COMPLIANCE_EVAL_TEMPLATE.format(user_prompt=user_prompt, content=content),
                                   thinking_budget=0)
        compliance = -1 if cr.get("error") else _parse_binary(cr["content"].strip())
    final = 0 if valid == 0 else (-1 if compliance < 0 else valid * compliance)
    style_extracted = style_and_extract(judge_engine, content)
    return {"task_id": task_id, "sample_index": sidx, "full_prompt": gen_prompt, "prompt": user_prompt,
            "generated_style": style, "style_source": source, "content": content,
            "style": style_extracted, "valid_score": valid, "compliance_score": compliance,
            "final_score": final}


def select_styles(full_sim, cand_global, num_samples, method, rng):
    """Pick num_samples style indices from the candidate global indices.
    farthest: greedy max-min on the style cosine submatrix (selection on STYLE text, fair).
    random : a plain random draw (the promptplus-style honest control)."""
    if method == "random":
        return rng.sample(list(cand_global), num_samples)
    sub = full_sim[np.ix_(cand_global, cand_global)]
    local = farthest_select(sub, num_samples)   # indices into cand_global, selection order
    return [cand_global[i] for i in local]


def run(num_workers, num_samples, num_each, temperature, top_p, top_k, split, val_repeat,
        output_folder, skip_eval, softprompt_styles_json, seed, select_method, max_prompts,
        style_source="mixed", decode_order="selection", style_pool_limit=STYLE_POOL_LIMIT,
        model=MODEL_NAME, judge_model="gemini-3.5-flash"):
    if num_each is None:
        num_each = num_samples
    run_settings = dict(locals())
    if output_folder is None:
        src_tag = "" if style_source == "gemini" else f"{style_source}_"
        output_folder = f"paper_{split}_exp_enhance_{src_tag}style_{_param_tag(temperature, top_p, top_k)}"
    output_dir = os.path.join(HISTORY_DIR, output_folder)

    # ---- style pools: Gemini's global pool (+ optional soft-prompt pool) ----
    gemini_pool = load_seed_pool("design")
    if style_pool_limit:
        # Truncate to the pool prefix so this run and promptplus/preprocess/training all
        # condition on the SAME style subset.
        gemini_pool = gemini_pool[:style_pool_limit]
        print(f"[Main] Style pool truncated to its first {len(gemini_pool)} styles "
              f"(style_pool_limit={style_pool_limit}).")
    soft_pool = [] if style_source == "gemini" else load_softprompt_pool(softprompt_styles_json)
    n_gem, n_soft = len(gemini_pool), len(soft_pool)
    draw_concepts(random.Random(seed), style_source, n_gem, n_soft, num_each, num_samples)
    run_settings["seed_pool"] = gemini_pool
    run_settings["surrogates"] = soft_pool
    run_settings["generation_model"] = model
    record_run_settings(output_dir, run_settings)
    all_styles = ([(s, "gemini") for s in gemini_pool] + [(s, "softprompt") for s in soft_pool])
    style_texts = [s for s, _ in all_styles]

    # ---- questions / split (identical to promptplus) ----
    prompts = load_prompts(PROMPT_JSON)
    total_q = len(prompts)
    prompt_items = list(enumerate(prompts))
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
    print("Explore-Sampling (pselect: over-generate + diverse-select on the STYLE dimension) - Design Proposal")
    print("=" * 60)
    print(f"  Generation: {model}  Judge (pinned): {judge_model}  workers={num_workers}   select_method={select_method}")
    print(f"  Style pools: {n_gem} Gemini + {n_soft} soft-prompt   style_source={style_source}")
    _draw = {"gemini": f"{n_cand} Gemini", "softprompt": f"{n_cand} soft-prompt"}.get(
        style_source, f"{num_each} Gemini + {num_each} soft-prompt")
    print(f"  Candidate draw: {_draw} ({n_cand}) -> farthest-select {num_samples}")
    print(f"  Selection space: STYLE text (Qwen3-Embedding-4B on {EMBED_DEVICE}) -- NOT design proposal (fair)")
    print(f"  Questions: {num_selected} ({split})   Output: {output_dir}")
    print("=" * 60)

    # ---- embed all styles ONCE; per-question selection is cheap numpy on the submatrix ----
    full_sim = None
    if select_method == "farthest":
        from utils import util_eval
        util_eval.EMBED_DEVICE = EMBED_DEVICE
        print(f"[Main] Embedding {len(style_texts)} styles (Qwen3-Embedding) for diverse-select ...")
        full_sim = util_eval.compute_similarity(style_texts)

    # ---- per question: draw n_cand candidate styles, farthest-select num_samples STYLES ----
    gen_tasks = []
    sel_sources_by_task = {}
    for task_id, user_prompt in prompt_items:
        rng = random.Random(seed + task_id)
        cand_global = draw_concepts(rng, style_source, n_gem, n_soft, num_each, num_samples)
        chosen = select_styles(full_sim, cand_global, num_samples,
                               select_method, random.Random(seed + task_id + 7919))
        # Only shuffle for the explicit order ablation.
        if decode_order == "shuffled":
            random.Random(seed + task_id + 104729).shuffle(chosen)
        sel_sources_by_task[task_id] = [all_styles[g][1] for g in chosen]
        for sidx, g in enumerate(chosen, 1):
            style, source = all_styles[g]
            gen_tasks.append((task_id, user_prompt, sidx, style, source))
    print(f"[Main] Generating {len(gen_tasks)} copies ({num_samples}/question, one per selected style) ...")

    # ---- threaded generation + scoring ----
    # Generation engine = model under test; judge engine = pinned scorer. Reuse one object when
    # the two names coincide to save connections.
    gen_engine = ChatGPTFallbackInference(model_name=model)
    judge_engine = GeminiInference(model_name=judge_model)
    results_by_task = {}
    done = 0
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        futs = {ex.submit(gen_style_copy, gen_engine, judge_engine, tid, sidx, q, style, src,
                          temperature, top_p, top_k): tid
                for (tid, q, sidx, style, src) in gen_tasks}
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
                print(f"[Main] {done}/{len(gen_tasks)} copies generated+scored")

    # ---- group, stats, save (samples ordered by selection order = sample_index) ----
    for task_id, user_prompt in prompt_items:
        samples = sorted(results_by_task.get(task_id, []), key=lambda x: x["sample_index"])
        if len(samples) != num_samples:
            raise RuntimeError(f"Task {task_id} produced {len(samples)}/{num_samples} samples.")
        styles = [s["style"] for s in samples]
        sel_styles = [s["generated_style"] for s in samples]
        sd = {}
        for s in styles:
            sd[s] = sd.get(s, 0) + 1
        vs = [s["valid_score"] for s in samples]; cs = [s["compliance_score"] for s in samples]
        fs = [s["final_score"] for s in samples]
        out = {"config": {"model": model, "judge_model": judge_model, "approach": "style_overgen_select",
                          "select_method": select_method, "style_source": style_source,
                          "num_each": num_each, "candidates_per_question": n_cand,
                          "selection_space": "style_text",
                          "gemini_pool_size": n_gem, "style_pool_limit": style_pool_limit,
                          "softprompt_pool_size": n_soft,
                          "prompt_template": PROMPT_TEMPLATE, "user_prompt": user_prompt,
                          "num_samples": num_samples, "split": split,
                          "pregenerated_styles_count": len(sel_styles),
                          "pregenerated_styles": sel_styles},
               "statistics": {"total_samples": len(samples),
                              "softprompt_styles_used": sum(1 for s in samples if s["style_source"] == "softprompt"),
                              "gemini_styles_used": sum(1 for s in samples if s["style_source"] == "gemini"),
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
    print(f"[Main] soft-prompt styles chosen by selection: {n_soft_sel}/{n_sel_total} "
          f"({100.0 * n_soft_sel / max(n_sel_total, 1):.0f}%)")
    if not skip_eval:
        run_final_evaluation(output_dir, embed_device=EMBED_DEVICE)


def parse_args():
    p = argparse.ArgumentParser(description="Fair style-dimension over-generate + diverse-select (design proposal)")
    p.add_argument("--model", type=str, default=MODEL_NAME,
                   help=f"Generation model under test (default: {MODEL_NAME})")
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
    p.add_argument("--softprompt_styles_json", type=str, default=DEFAULT_SOFTPROMPT_STYLES,
                   help="Greedy Qwen3 style-surrogate JSON (default: task surrogate_pool/soft_prompts/self_descriptions.json).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--select_method", type=str, choices=["farthest", "random"], default="farthest",
                   help="farthest = diverse-select on STYLE embeddings (fair); random = promptplus control")
    p.add_argument('--style_source', type=str, choices=['gemini', 'softprompt', 'mixed'], default='mixed', help='mixed: equal seed and surrogate draws (paper). gemini: seed only. softprompt: surrogate only.')
    p.add_argument('--decode_order', type=str, choices=['shuffled', 'selection'], default='selection', help='Use native farthest-point order (paper), or shuffle the selected inputs for an order ablation.')
    p.add_argument("--num_prompts", type=int, default=None, help="Limit the number of distinct prompts drawn from the selected split.")
    p.add_argument("--style_pool_limit", type=int, default=STYLE_POOL_LIMIT,
                   help="use only the first N styles of the pre-generated pool, so pselect / "
                        "promptplus / explore_preprocess / explore_training condition on the SAME "
                        f"style subset (default: {STYLE_POOL_LIMIT}; pass 0 for the whole pool)")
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
        softprompt_styles_json=a.softprompt_styles_json, seed=a.seed,
        select_method=a.select_method, max_prompts=a.num_prompts, style_source=a.style_source,
        decode_order=a.decode_order, style_pool_limit=a.style_pool_limit,
        model=a.model, judge_model=a.judge_model)
