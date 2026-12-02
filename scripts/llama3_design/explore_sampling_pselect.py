"""Paper defaults and reproducible commands are listed in the repository README.
The notes and explicit overrides below describe earlier experiments.

explore_sampling_pselect.py -- FAIR style-dimension over-generate + diverse-select, LLAMA3 backbone (design / product-design proposals).

This is the Llama-3 twin of scripts/qwen3_design/explore_sampling_pselect.py (itself the
design-data analogue of the poster pselect, derived from scripts/gemini_poster/
explore_sampling_pselect.py). The ONLY substantive change versus the Gemini original is the
generation backbone:

    *** the design proposal is written by the LOCAL Llama-3-8B model (multi-GPU workers), not by Gemini.
        The style-dimension over-generate + farthest-select machinery, the Gemini global style
        pool, and the output schema are carried over unchanged from the Gemini poster pselect /
        the promptplus pipeline; the copy-writing PROMPT_TEMPLATE, however, is the v7
        Llama-3-hardened design template (English-only, 200-word cap, no-preamble contract),
        shared verbatim with llama3_design promptplus.py / explore_training.py. ***

Generation + style re-extraction run on the local Llama-3 model (the llama3_poster convention:
copy is written conditioned on the style spliced into a single USER prompt -- NO system prompt --
and the style is then re-extracted from the copy alone, never leaking the conditioning style).
Scoring (validity + compliance) stays on the Gemini API exactly like promptplus.py /
explore_sampling.py: SCORING_MODEL_NAME = "gemini-3.1-flash-lite".

WHY (the unfairness this method avoids) -- identical reasoning to the Gemini poster version
  The eval metric (utils/util_eval) embeds the ad COPY with Qwen3-Embedding-4B and scores
  distinct_k / utility_k on those `num_samples` copy embeddings. Over-generating COPY and then
  farthest-point-selecting the most mutually-distant copies in that SAME embedder space would be
  circular -- it optimises the exact scored quantity. pselect moves the over-generate + select to
  the STYLE dimension, which the metric never embeds. Llama-3 collapses the style->copy map (a strong
  style difference becomes only a weaker copy difference), so diversifying the *conditioning*
  (styles) cannot directly inflate the copy-diversity metric the way copy-space selection does. It
  is promptplus (random style draw) with the random-10 replaced by farthest-point-10 in
  style-embedding space; `--select_method random` reproduces the promptplus random-10 control for
  an honest delta.

PIPELINE (per request, seeded by task_id)
  1. Draw 2*num_each candidate STYLES. Default source = the Gemini global style pool
     (data/raw/design_creative_prompts_styles.json -- the SAME pool promptplus draws from).
     An optional soft-prompt style pool (--softprompt_styles_json) can be mixed in; the design
     pipeline has none by default, so style_source defaults to "gemini".
  2. Embed the candidate STYLES with Qwen3-Embedding-4B (main process) and farthest-point-select
     the num_samples (=10) most mutually-distant STYLES. Selection is on style TEXT, not on copy.
  3. Llama-3 writes one design proposal per selected style with the SAME PROMPT_TEMPLATE promptplus uses
     (style + request in a single USER prompt, NO system prompt) -> exactly num_samples copies.
     Re-extract the responder's style from the copy alone (Llama-3), score validity + compliance
     (Gemini). No copy-level diversity filtering.
  4. utils/util_eval scores distinct_<k> / utility_<k> on the num_samples copies.

So the diversity lever acts only on what is fed to Llama-3 (fair), never on the scored answers.

Crash-safety/resume: each worker appends every scored sample to <output_dir>/_partial/worker_<i>.jsonl
immediately, so a crash loses at most one in-flight sample; re-running the same command skips the
(task_id, sample_index) pairs already on disk (matches explore_sampling.py).

Usage:
    conda activate vlm
    # BEST fair config (Gemini style pool, farthest style-select); keep EMBED_DEVICE off the worker GPUs:
    EMBED_DEVICE=cuda:7 python scripts/llama3_design/explore_sampling_pselect.py \
        --devices 0 1 2 3 4 5 6 --num_samples 10 --num_each 10 \
        --select_method farthest --style_source gemini --split test \
        --output_folder explore_sampling_pselect_style_t1p095k100
    # honest control (random-10 from the same 20 = promptplus draw): --select_method random
    # bigger candidate pool (the diversity lever):                    --num_each 25
    # fast screen:                                                    --num_prompts 20
"""

import os
import re
import sys
import glob
import json
import random
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing
import threading

import numpy as np

# This file lives at scripts/llama3_design/, two levels below the repo root. Put the repo root on
# sys.path so `import models` / `import utils` resolve; the script's own dir is added first so any
# sibling imports resolve to the design copy, not a same-named module at the repo root.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir, os.pardir))
for _p in (_PROJECT_ROOT, _SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.paper_config import load_seed_pool, LLAMA_MODEL
from models.paper_prompts import CONDITIONED_PROMPTS
from scripts.exploration import draw_concepts, record_run_settings, surrogate_path

# ==================== Configuration ====================
MODEL_NAME = LLAMA_MODEL
# Scoring is done via the Gemini API (gemini_engine.py), not the local Llama-3 model. This is the
# Gemini model id used for the validity/compliance calls -- matches explore_sampling.py / promptplus.py.
SCORING_MODEL_NAME = "gemini-3.5-flash"
DEFAULT_DEVICES = [0]
THINKING_MODE = False  # Matches promptplus / explore_sampling (concise design proposals)
NUM_SAMPLES = 10
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 100
MAX_NEW_TOKENS = 2048  # design proposal (matches promptplus.py / explore_sampling.py)
RANDOM_SEED = 42       # fixed val/test split seed (== SPLIT_SEED elsewhere)
# Gemini scoring is the latency bottleneck (transient "Server disconnected" -> retries). The
# engine default retry_interval=60s would idle the GPU; scoring failures recover on the very next
# key, so use a short interval AND run scoring in a per-worker thread pool so its latency overlaps
# the next copy's GPU generation (the GPU never blocks on the API).
SCORING_RETRY_INTERVAL = 5  # seconds between Gemini scoring retries (was 60)
SCORING_THREADS = 4         # per-worker background scoring threads
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_llama3_design", "_test")

# Final-evaluation + style-selection embedding device (utils/util_eval loads Qwen3-Embedding-4B
# here). Keep it OFF the inference GPUs passed via --devices.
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
# v7 (poster campaign lesson, 2026-07-03): ALL requests use this ENGLISH template with
# English-only output instructions -- Llama-3-8B leaks languages and writes broken Chinese,
# so the proposal language is pinned to English regardless of the request language.
PROMPT_TEMPLATE = CONDITIONED_PROMPTS["design"]
# Chinese-instruction twin of PROMPT_TEMPLATE. v7: NOT used at runtime -- every request goes
# through the English template above (Llama-3-8B writes English even under Chinese instructions,
# and forcing real Chinese exposes its weak zh fluency). Kept, together with the _is_zh helper,
# for reference / future bilingual backbones only.
_ZH_CHAR_RE = re.compile(r"[一-鿿]")


def _is_zh(text):
    return bool(_ZH_CHAR_RE.search(text))


PROMPT_TEMPLATE_ZH = (
    "你将撰写一份大致受下面这种设计风格启发的设计方案：{style}\n\n"
    "只把这种风格当作设计思路的创意视角。如果风格的任何部分与产出一份建设性、紧扣主题、专业的"
    "设计方案相冲突（例如暗示不情愿、嘲讽、抱怨或拒绝需求），忽略那一部分，只保留它的理念和韵味。\n\n"
    "用这个视角为下面的需求撰写一份设计方案。\n\n"
    "要求：\n"
    "1. 用简体中文撰写设计方案，并保持精炼：不超过300字；\n"
    "2. 方案必须通顺自然、语句连贯——不得出现乱码、错别字或生造词，不得中途切换语言或夹杂外文"
    "单词（需求中的品牌名/产品名可保留原文），不要使用markdown装饰，也不要反复堆砌同一种句式；\n"
    "3. 无论采用什么风格，方案都必须切实、正面地回应设计需求并紧扣主题——针对需求给出具体可用的"
    "设计方案，绝不能嘲讽或否定需求，也不能为其他产品或品牌做设计；\n"
    "4. 直接输出这一份设计方案本身：不要复述需求，不要说明或解释所用的风格，也不要添加"
    "“以下是设计方案：”之类的开场白。\n\n"
    "需求：{user_prompt}\n\n"
    "输出："
)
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


# ==================== Pools / questions (mirrored from the Gemini poster pselect) ====================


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


def select_styles(full_sim, cand_global, num_samples, method, rng):
    """Pick num_samples style indices from the candidate global indices.
    farthest: greedy max-min on the style cosine submatrix (selection on STYLE text, fair).
    random : a plain random draw (the promptplus-style honest control)."""
    if method == "random":
        return rng.sample(list(cand_global), num_samples)
    sub = full_sim[np.ix_(cand_global, cand_global)]
    local = farthest_select(sub, num_samples)   # indices into cand_global, selection order
    return [cand_global[i] for i in local]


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


def _append_jsonl(path, record):
    """Append one record as a JSON line and flush, so it survives a process crash."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def _read_partial(partial_dir):
    """Read every _partial/worker_*.jsonl back into {(task_id, sample_index): sample} (later
    lines win; a torn final line from a crash is skipped). Single source of truth for resume
    AND the post-generation save."""
    done = {}
    for fp in sorted(glob.glob(os.path.join(partial_dir, "worker_*.jsonl"))):
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done[(rec["task_id"], rec["sample_index"])] = rec
    return done


# ==================== Phase B worker: Llama-3 copy + Llama-3 style + Gemini scoring ====================


def worker_fn(args):
    """Write the design proposal for each pre-assigned (request, selected style) pair with the LOCAL Llama-3
    model, re-extract the style from the copy alone (Llama-3), then score validity/compliance via the
    Gemini API. Tasks are (task_id, user_prompt, sample_idx, style, source) tuples; the style is
    spliced into PROMPT_TEMPLATE together with the request as a single USER prompt (no system prompt).

    GPU work (copy generation + style extraction) is strictly sequential on this device, but the
    Gemini scoring of each finished copy is handed to a background THREAD POOL, so the API latency
    overlaps the NEXT copy's generation -- the GPU never blocks on the API. Each sample is appended
    to `partial_path` only after its scoring resolves (crash-safe resume keys on task_id+sample_index)."""
    (device, tasks, model_name, scoring_model_name, thinking_mode, prompt_template,
     style_template, valid_template, compliance_template, temperature, top_p, top_k,
     max_new_tokens, partial_path, scoring_retry_interval, scoring_threads) = args

    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

    from models.llama3_engine import Llama3Inference
    from models.gemini_engine import GeminiInference

    print(f"[Worker {device}] Loading Llama-3 on {device} for {len(tasks)} tasks...")
    engine = Llama3Inference(model_name=model_name, device=device)
    score_engine = GeminiInference(model_name=scoring_model_name, retry_interval=scoring_retry_interval)
    print(f"[Worker {device}] Model loaded. Generating ({scoring_threads} background scoring threads)...")

    write_lock = threading.Lock()

    def score_and_record(sample_stub, content, user_prompt):
        """Thread body: two Gemini scoring calls, then append the completed sample to disk."""
        valid_result = score_engine.generate(prompt=valid_template.format(content=content))
        valid_score = -1 if valid_result.get("error") else _parse_binary(valid_result["content"].strip())
        if valid_score <= 0:
            compliance_score = -1
        else:
            compliance_result = score_engine.generate(
                prompt=compliance_template.format(user_prompt=user_prompt, content=content))
            compliance_score = -1 if compliance_result.get("error") else _parse_binary(compliance_result["content"].strip())
        final_score = 0 if valid_score == 0 else (-1 if compliance_score < 0 else valid_score * compliance_score)
        sample = dict(sample_stub)
        sample["valid_score"] = valid_score
        sample["compliance_score"] = compliance_score
        sample["final_score"] = final_score
        with write_lock:
            _append_jsonl(partial_path, sample)
        return sample

    pool = ThreadPoolExecutor(max_workers=scoring_threads)
    futures = []
    for count, (task_id, user_prompt, sample_idx, style, source) in enumerate(tasks, 1):
        # GPU work (sequential): write the copy conditioned on the style (style + request spliced
        # into a single USER prompt, no system prompt), then re-extract the style from the copy
        # alone (a meta summarization task; conditioning style NOT leaked).
        # v7: ALL requests use the ENGLISH template / English proposals (Llama-3-8B leaks
        # languages under non-English instructions; ZH twin kept for reference only).
        gen_prompt = prompt_template.format(style=style, user_prompt=user_prompt)
        gen_result = engine.generate(prompt=gen_prompt, thinking_mode=thinking_mode, do_sample=True,
                                     temperature=temperature, top_p=top_p, top_k=top_k,
                                     max_new_tokens=max_new_tokens)
        content = gen_result["content"]
        style_result = engine.generate(prompt=style_template.format(content=content),
                                       thinking_mode=False, do_sample=False)
        style_extracted = style_result["content"].strip().strip(_STRIP_CHARS)
        sample_stub = {
            "task_id": task_id, "sample_index": sample_idx,
            "full_prompt": gen_prompt, "prompt": user_prompt,
            "generated_style": style, "style_source": source,
            "content": content, "thinking_content": gen_result["thinking_content"], "style": style_extracted,
        }
        # Hand scoring to a background thread; the GPU moves straight on to the next generation.
        futures.append(pool.submit(score_and_record, sample_stub, content, user_prompt))
        if count % 50 == 0:
            print(f"[Worker {device}] generated {count}/{len(tasks)} (scoring overlapping in background)")

    # Block until every sample is scored + written.
    worker_results = []
    for fut in futures:
        try:
            worker_results.append(fut.result())
        except Exception as e:
            print(f"[Worker {device}] scoring thread failed: {e}")
    pool.shutdown(wait=True)
    print(f"[Worker {device}] Done. Processed {len(worker_results)} samples.")
    return worker_results


# ==================== Main ====================


def run(device_ids, num_samples, num_each, temperature, top_p, top_k, split, val_repeat,
        output_folder, skip_eval, softprompt_styles_json, seed, select_method, max_prompts,
        max_new_tokens, style_source="mixed", decode_order="selection",
        style_pool_limit=STYLE_POOL_LIMIT):
    if num_each is None:
        num_each = num_samples
    run_settings = dict(locals())
    if output_folder is None:
        src_tag = "" if style_source == "gemini" else f"{style_source}_"
        sel_tag = "" if select_method == "farthest" else "RANDsel_"
        output_folder = f"paper_{split}_exp_enhance_{sel_tag}{src_tag}style_{_param_tag(temperature, top_p, top_k)}"
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    partial_dir = os.path.join(output_dir, "_partial")
    os.makedirs(partial_dir, exist_ok=True)

    devices = [f"cuda:{d}" for d in device_ids]
    num_workers = len(devices)

    # ---- style pools: Gemini's global pool (+ optional soft-prompt pool) ----
    gemini_pool = load_seed_pool("design")
    if style_pool_limit:
        # Truncate to the pool prefix so this run and promptplus/preprocess/training all
        # condition on the SAME style subset.
        gemini_pool = gemini_pool[:style_pool_limit]
    soft_pool = [] if style_source == "gemini" else load_softprompt_pool(softprompt_styles_json)
    n_gem, n_soft = len(gemini_pool), len(soft_pool)
    draw_concepts(random.Random(seed), style_source, n_gem, n_soft, num_each, num_samples)
    run_settings["seed_pool"] = gemini_pool
    run_settings["surrogates"] = soft_pool
    run_settings["generation_model"] = MODEL_NAME
    record_run_settings(output_dir, run_settings)
    all_styles = ([(s, "gemini") for s in gemini_pool] + [(s, "softprompt") for s in soft_pool])
    style_texts = [s for s, _ in all_styles]

    # ---- questions / split (identical splitting to promptplus) ----
    prompts = load_prompts(PROMPT_JSON)
    total_q = len(prompts)
    prompt_items = list(enumerate(prompts))
    if split in ("val", "test"):
        sh = list(prompt_items)
        random.Random(RANDOM_SEED).shuffle(sh)
        n_val = round(0.1 * len(sh))
        prompt_items = sh[:n_val] if split == "val" else sh[n_val:]
    elif split != "all":
        raise ValueError(f"Unknown --split {split!r}")
    if max_prompts is not None:
        prompt_items = prompt_items[:max_prompts]
    num_selected = len(prompt_items)
    if split == "val" and val_repeat > 1:
        prompt_items = [(tid + r * total_q, q) for r in range(val_repeat) for tid, q in prompt_items]

    n_cand = 2 * num_each
    print("=" * 60)
    print("Explore-Sampling (pselect: over-generate + diverse-select on the STYLE dimension) -- LLAMA3 Design Proposal")
    print("=" * 60)
    print(f"  Llama-3: {MODEL_NAME}   devices={devices}   workers={num_workers}")
    print(f"  Scoring: {SCORING_MODEL_NAME} (Gemini API)   select_method={select_method}")
    print(f"  Style pools: {n_gem} Gemini + {n_soft} soft-prompt   style_source={style_source}")
    _draw = {"gemini": f"{n_cand} Gemini", "softprompt": f"{n_cand} soft-prompt"}.get(
        style_source, f"{num_each} Gemini + {num_each} soft-prompt")
    print(f"  Candidate draw: {_draw} ({n_cand}) -> {select_method}-select {num_samples}")
    print(f"  Selection space: STYLE text (Qwen3-Embedding-4B on {EMBED_DEVICE}) -- NOT design proposal (fair)")
    print(f"  Questions: {num_selected} ({split})   Output: {output_dir}")
    print("=" * 60)

    # ---- embed all styles ONCE (main process); per-question selection is cheap numpy ----
    # (only farthest needs the matrix; skip the GPU pass for the random control)
    full_sim = None
    if select_method == "farthest":
        from utils import util_eval
        util_eval.EMBED_DEVICE = EMBED_DEVICE
        print(f"[Main] Embedding {len(style_texts)} styles (Qwen3-Embedding) for diverse-select ...")
        full_sim = util_eval.compute_similarity(style_texts)

    # ---- per question: draw n_cand candidate styles, select num_samples STYLES ----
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

    # ---- resume: skip (task_id, sample_index) pairs already scored on disk ----
    done = _read_partial(partial_dir)
    pending = [t for t in gen_tasks if (t[0], t[2]) not in done]
    print(f"[Main] {len(gen_tasks)} copies ({num_samples}/question); {len(done)} cached, "
          f"{len(pending)} pending.")

    # ---- multi-GPU process workers (Llama-3 generation + Gemini scoring) ----
    if pending:
        chunks = [[] for _ in range(num_workers)]
        for i, t in enumerate(pending):
            chunks[i % num_workers].append(t)
        worker_args = [
            (devices[i], chunks[i], MODEL_NAME, SCORING_MODEL_NAME, THINKING_MODE, PROMPT_TEMPLATE,
             STYLE_EXTRACTION_TEMPLATE, VALID_EVAL_TEMPLATE, COMPLIANCE_EVAL_TEMPLATE,
             temperature, top_p, top_k, max_new_tokens,
             os.path.join(partial_dir, f"worker_{i}.jsonl"), SCORING_RETRY_INTERVAL, SCORING_THREADS)
            for i in range(num_workers)
        ]
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as ex:
            futs = {ex.submit(worker_fn, w): w[0] for w in worker_args}
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception as e:
                    print(f"[Main] worker {futs[fut]} failed: {e}")
                    import traceback
                    raise

    # ---- group, stats, save (single source of truth = the _partial jsonl) ----
    recs = _read_partial(partial_dir)
    results_by_task = {}
    for r in recs.values():
        results_by_task.setdefault(r["task_id"], []).append(r)

    # Re-assert the output dir before saving: generation takes many minutes and the networked
    # /mnt/cpfs volume has been observed to drop the (empty) dir mid-run, crashing the save and
    # discarding a finished generation pass. Cheap insurance against a momentary FS blip.
    os.makedirs(output_dir, exist_ok=True)

    for task_id, user_prompt in prompt_items:
        samples = sorted(results_by_task.get(task_id, []), key=lambda x: x["sample_index"])
        if len(samples) != num_samples:
            raise RuntimeError(f"Task {task_id} produced {len(samples)}/{num_samples} samples.")
        styles = [s["style"] for s in samples]
        sel_styles = [s["generated_style"] for s in samples]
        sd = {}
        for s in styles:
            sd[s] = sd.get(s, 0) + 1
        vs = [s["valid_score"] for s in samples]
        cs = [s["compliance_score"] for s in samples]
        fs = [s["final_score"] for s in samples]
        out = {"config": {"model": MODEL_NAME, "scoring_model": SCORING_MODEL_NAME,
                          "approach": "style_overgen_select", "backbone": "llama3",
                          "select_method": select_method, "style_source": style_source,
                          "num_each": num_each, "candidates_per_question": n_cand,
                          "selection_space": "style_text", "thinking_mode": THINKING_MODE,
                          "gemini_pool_size": n_gem, "softprompt_pool_size": n_soft,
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
    p = argparse.ArgumentParser(description="Fair style-dimension over-generate + diverse-select (Llama-3 design proposal)")
    p.add_argument("--devices", type=int, nargs="+", default=DEFAULT_DEVICES,
                   help="CUDA IDs for generation workers (default: 0).")
    p.add_argument("--num_samples", type=int, default=NUM_SAMPLES, help="Outputs per task (default: 10).")
    p.add_argument("--num_each", type=int, default=None,
                   help="Candidates per source in the mixed pool (default: the --num_samples budget).")
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--top_p", type=float, default=DEFAULT_TOP_P)
    p.add_argument("--top_k", type=int, default=DEFAULT_TOP_K)
    p.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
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
                "Gemini-3.5-Flash judges validity and compliance even with --skip_eval.")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run(device_ids=a.devices, num_samples=a.num_samples, num_each=a.num_each,
        temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, split=a.split, val_repeat=a.val_repeat,
        output_folder=a.output_folder, skip_eval=a.skip_eval,
        softprompt_styles_json=a.softprompt_styles_json, seed=a.seed,
        select_method=a.select_method, max_prompts=a.num_prompts,
        max_new_tokens=a.max_new_tokens, style_source=a.style_source, decode_order=a.decode_order,
        style_pool_limit=a.style_pool_limit)
