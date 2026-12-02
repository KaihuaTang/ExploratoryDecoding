"""Paper defaults and reproducible commands are listed in the repository README.
The notes and explicit overrides below describe earlier experiments.

explore_sampling_pselect.py -- FAIR style-dimension over-generate + diverse-select, LLAMA3 backbone (poster / ad-copy).

This is the Llama-3 poster analogue of scripts/llama3_persona/explore_sampling_pselect.py: the
soft-prompt style pool is SAMPLED ON THE FLY from the explore_training distillates (no
pre-computed static pool file), then mixed with the Gemini global style pool and diverse-selected
per request on the STYLE dimension.

Generation + style re-extraction run on the local Llama-3 model (the llama3_poster convention:
copy is written from a single combined USER prompt -- NO system prompt -- and the style is then
re-extracted from the copy alone, never leaking the conditioning). Scoring (validity + compliance)
stays on the Gemini API exactly like promptplus.py / explore_sampling.py:
SCORING_MODEL_NAME = "gemini-3.1-flash-lite".

WHY (the unfairness this method avoids) -- identical reasoning to the Gemini poster version
  The eval metric (utils/util_eval) embeds the ad COPY with Qwen3-Embedding-4B and scores
  distinct_k / utility_k on those `num_samples` copy embeddings. Over-generating COPY and then
  farthest-point-selecting the most mutually-distant copies in that SAME embedder space would be
  circular -- it optimises the exact scored quantity. pselect moves the over-generate + select to
  the STYLE dimension, which the metric never embeds. Llama-3 collapses the style->copy map (a strong
  style difference becomes only a weaker copy difference), so diversifying the *conditioning*
  (styles) cannot directly inflate the copy-diversity metric the way copy-space selection does.
  `--select_method random` reproduces the promptplus-style random draw for an honest delta.

POSTER ADAPTATION of the persona selfdesc bridge
  The persona pipeline decodes each sampled soft prompt into a natural-language SELF-DESCRIPTION
  (its explore_training distils a self-introduction anchor). Poster ad styles have NO such anchor
  (explore_training.py: styles are behaviours, not identities), so the poster bridge follows the
  pipeline's own style-readout convention instead:
      sampled soft prompt --greedy copy for a FIXED synthetic probe request (v12 template,
      marker splice)--> probe ad copy --STYLE_EXTRACTION (copy alone)--> short style TEXT.
  That extracted text is format-matched to the Gemini pool entries (short names/phrases) and is
  used ONLY for the embedding-space selection. It is NEVER used as conditioning: a selected
  soft-prompt candidate generates from the SOFT PROMPT ITSELF, spliced at the marker -- the exact
  explore_sampling.py harness -- so no distilled behaviour is lost through a lossy text bridge.
  The probe request is synthetic (not a bi.csv request): nothing from any evaluated split leaks
  into the pool construction, and probe copies are never scored.

PROMPT FAIRNESS (vs explore_sampling.py / promptplus.py)
  Both Phase-B conditioning forms share the byte-identical v12 template text:
    * soft-prompt candidates: the checkpoint's trained template (marker at the {style} slot),
      soft prompt spliced in -- EXACTLY explore_sampling.py's generation call;
    * Gemini-pool candidates: the SAME template with the marker turned back into a literal
      {style} slot and filled with the style text -- EXACTLY promptplus.py's generation call.
  The text form is DERIVED from the trained template at runtime (marker -> {style}), so the two
  branches cannot drift apart.

PIPELINE
  0. Build the soft-prompt style pool IN-PROCESS (once, cached under the output dir):
       Phase A  (CPU)   : sample SOFTPROMPT_POOL_SIZE diverse STYLE soft prompts from the Llama-3
                          explore_training distillates (begin/end fixed) using explore_sampling.py's
                          sampler + the poster-test winner hyperparameters (mixed_smote extrap +
                          novelty selection).
       Phase SX (Llama-3): greedy-decode each sampled soft prompt into a probe ad copy for the
                          fixed STYLE_PROBE_REQUEST and extract its style text (selection
                          surrogate only). (--softprompt_styles_json restores the old
                          static-text-pool behaviour.)
  Then, per request (seeded by task_id):
  1. Draw num_each styles from the Gemini global pool (data/raw/poster_creative_prompts_styles_en
     .json -- the SAME pool promptplus draws from) AND num_each from the sampled soft-prompt pool.
     Default num_each = num_samples, so 10 + 10 = 20 candidates (--style_source picks the mix).
  2. Embed the candidate style TEXTS with Qwen3-Embedding-4B (main process) and farthest-point-
     select the num_samples (=10) most mutually-distant STYLES. Selection is on style TEXT, never
     on copy.
  3. Llama-3 writes one ad copy per selected style -> exactly num_samples copies (soft-prompt
     splice or literal text fill, see PROMPT FAIRNESS). Re-extract the responder's style from the
     copy alone (Llama-3), score validity + compliance (Gemini). No copy-level diversity filtering.
  4. utils/util_eval scores distinct_<k> / utility_<k> on the num_samples copies.

So the diversity lever acts only on what is fed to Llama-3 (fair), never on the scored answers.

Crash-safety/resume: each worker appends every scored sample to <output_dir>/_partial/worker_<i>.jsonl
immediately, so a crash loses at most one in-flight sample; re-running the same command skips the
(task_id, sample_index) pairs already on disk (matches explore_sampling.py).

Usage:
    conda activate vlm
    # BEST fair config (mixed pool, farthest style-select); keep EMBED_DEVICE off the worker GPUs:
    EMBED_DEVICE=cuda:7 python scripts/llama3_poster/explore_sampling_pselect.py \
        --devices 0 1 2 3 4 5 6 --num_samples 10 --num_each 10 \
        --select_method farthest --style_source mixed --split test \
        --output_folder explore_sampling_pselect_style_t1p095k100
    # honest control (random-10 from the same 20 = promptplus-style draw): --select_method random
    # single-source ablations:                       --style_source {gemini,softprompt}
    # bigger candidate pool (the poster diversity lever):               --num_each 25
    # fast screen:                                                      --num_prompts 20
"""

import os
import re
import sys
import csv
import glob
import json
import random
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing
import threading

import numpy as np

# This file lives at scripts/llama3_poster/, two levels below the repo root. Put the repo root on
# sys.path so `import models` / `import utils` resolve; the script's own dir is added first so the
# sibling imports below (explore_sampling / explore_training) resolve to the poster copies, not a
# same-named module elsewhere.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir, os.pardir))
for _p in (_PROJECT_ROOT, _SCRIPT_DIR):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

# The soft-prompt style pool is SAMPLED on the fly with explore_sampling.py's sampler machinery
# (read-only reuse; already on sys.path via _SCRIPT_DIR). explore_training supplies the canonical
# v12 marker template (the harness every soft prompt was distilled in).
from scripts.llama3_poster import explore_sampling as es
from scripts.llama3_poster.explore_training import PROMPT_TEMPLATE as TRAIN_PROMPT_TEMPLATE
from models.paper_config import SOFT_PROMPT_MARKER

from models.paper_config import load_seed_pool, LLAMA_MODEL
from models.paper_prompts import CONDITIONED_PROMPTS
from scripts.exploration import draw_concepts, record_run_settings, surrogate_path

# ==================== Configuration ====================
MODEL_NAME = LLAMA_MODEL
# Scoring is done via the Gemini API (gemini_engine.py), not the local Llama-3 model. This is the
# Gemini model id used for the validity/compliance calls -- matches explore_sampling.py / promptplus.py.
SCORING_MODEL_NAME = "gemini-3.5-flash"
DEFAULT_DEVICES = [0]
THINKING_MODE = False  # Matches promptplus / explore_sampling (concise ad copy)
NUM_SAMPLES = 10
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 100
MAX_NEW_TOKENS = 2048  # ad copy (matches promptplus.py / explore_sampling.py)
RANDOM_SEED = 42       # fixed val/test split seed (== SPLIT_SEED elsewhere)
# Gemini scoring is the latency bottleneck (transient "Server disconnected" -> retries). The
# engine default retry_interval=60s would idle the GPU; scoring failures recover on the very next
# key, so use a short interval AND run scoring in a per-worker thread pool so its latency overlaps
# the next copy's GPU generation (the GPU never blocks on the API).
SCORING_RETRY_INTERVAL = 5  # seconds between Gemini scoring retries (was 60)
SCORING_THREADS = 4         # per-worker background scoring threads
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_llama3_poster", "_test")

# Final-evaluation + style-selection embedding device (utils/util_eval loads Qwen3-Embedding-4B
# here). Keep it OFF the inference GPUs passed via --devices.
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:0")

# Advertising requests (column "user_prompt", bilingual) -- identical source/split to promptplus.
PROMPT_CSV = os.path.join(_PROJECT_ROOT, "data", "raw", "poster_creative_prompts_bi.csv")
# Gemini's pre-generated global ad-style pool (== promptplus's pool: the all-English _en.json per
# the 2026-07-03 user decision -- copy/styles are English while the user prompts stay bilingual).
STYLE_POOL_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "poster_creative_prompts_styles_en.json")
# Optional STATIC soft-prompt style pool override (--softprompt_styles_json). Default None =
# sample the pool dynamically (Phase A + Phase SX below).
DEFAULT_SOFTPROMPT_STYLES = surrogate_path(_PROJECT_ROOT, "poster")

# ---- soft-prompt style pool: SAMPLED + style-extracted (Phase A + Phase SX) ----
# The soft-prompt style candidates are sampled on the fly from the Llama-3 explore_training
# distillates using explore_sampling.py's sampler machinery with the poster-test winner
# hyperparameters (mixed_smote extrap + farthest-point novelty selection -- the config that beat
# promptplus on all three dashboard metrics, see 20260703 explore campaign log). Each sampled
# STYLE soft prompt is then bridged to a short style TEXT for the embedding-space selection: a
# greedy probe copy in its own training harness + STYLE_EXTRACTION from the copy alone (the
# poster's native style readout -- there is no persona-style self-description anchor).
SOFTPROMPT_TRAIN_DIR = os.path.join(_PROJECT_ROOT, "_history_llama3_poster")
SOFTPROMPT_SOURCE_FOLDER = "explore_training_K1_nvt4"
SOFTPROMPT_POOL_SIZE = 100        # sampled soft prompts in the pool (== Gemini pool size)
# explore_sampling sampler hyperparameters (== the poster explore_sampling tuned winner).
SOFTPROMPT_SAMPLER = "mixed_smote"
SOFTPROMPT_SCALE = 1.0
SOFTPROMPT_SEED = 42
SOFTPROMPT_K_NEIGHBORS = 5  # == explore_sampling tuned winner (2026-07-05 sweep: k=5 Pareto-best)
SOFTPROMPT_MAX_ANCHOR_WEIGHT = 0.5
SOFTPROMPT_MIXED_MODE = "extrap"
SOFTPROMPT_INTERP_RATIO = 0.5
SOFTPROMPT_NORM_MATCH = True
SOFTPROMPT_NOVELTY_POOL_MULT = 50
SOFTPROMPT_NOVELTY_WHITEN_DIM = 64
SOFTPROMPT_NOVELTY_QUALITY_KEEP = 1.0  # 1.0 = pure farthest-point novelty (no recon pre-filter)
# Phase SX probe: a FIXED synthetic advertising request (English, concrete fictional brand so the
# v12 rules have a product to name). NOT a bi.csv request -- nothing from any evaluated split
# leaks into pool construction, and the probe copies are never scored. Greedy decode: diversity
# comes from the sampled soft prompts, not from sampling the probe.
STYLE_PROBE_REQUEST = ("I need a piece of advertising copy for a new bottled water brand "
                       "called Aqua Pura.")
STYLE_PROBE_MAX_NEW_TOKENS = 300  # copy is capped at 100 words by the template
# One-off device for the Llama-3 probe/extraction decode; freed before the embedding pass and the
# generation workers, so it can share EMBED_DEVICE (kept OFF the --devices worker GPUs).
STYLE_DECODE_DEVICE = os.environ.get("STYLE_DECODE_DEVICE", EMBED_DEVICE)

# Copy-writing prompts. BOTH Phase-B conditioning forms derive from explore_training's canonical
# v12 marker template, so they share byte-identical instruction text (see PROMPT FAIRNESS in the
# module docstring). At run time the authoritative marker template is re-read from the soft-prompt
# checkpoints themselves (es.load_source_styles drift-warns); these module-level values are the
# canonical defaults (static-pool mode / gemini-only mode / config records).
#   SP_PROMPT_TEMPLATE : marker at the {style} slot -> soft-prompt splice (explore_sampling harness)
#   PROMPT_TEMPLATE    : literal {style} slot       -> style-text fill    (promptplus harness)
SP_PROMPT_TEMPLATE = TRAIN_PROMPT_TEMPLATE
PROMPT_TEMPLATE = CONDITIONED_PROMPTS["poster"]
STYLE_EXTRACTION_TEMPLATE = (
    "Summarize, in a single word or short phrase, the advertising style of the following ad copy. "
    "Output only that style name, with nothing else:\n\n{content}\n\n"
    "Output:"
)
# Chinese-instruction twin of PROMPT_TEMPLATE, kept VERBATIM from promptplus.py's
# PROMPT_TEMPLATE_ZH. v7 (user decision 2026-07-03): ALL requests use the English template and
# English copy -- Llama-3-8B writes English even under Chinese instructions, and forcing real
# Chinese exposes its weak zh fluency (see the 20260703 campaign log). The twin is kept for
# reference / future bilingual backbones (selected per request via _is_zh), NOT used at runtime.
_ZH_CHAR_RE = re.compile(r"[一-鿿]")


def _is_zh(text):
    return bool(_ZH_CHAR_RE.search(text))


PROMPT_TEMPLATE_ZH = (
    "你将使用下面这种广告文案风格来撰写文案：{style}\n\n"
    "完全采用这种风格的语气和创意方式，为下面的需求撰写广告文案。\n\n"
    "要求：\n"
    "1. 用简体中文撰写文案，并保持精炼：不超过150字；\n"
    "2. 即使需求提到海报或设计，本阶段也只输出广告文案的文字本身：不要描述海报的画面、图像、"
    "排版、颜色、字体或设计，也不要包含任何舞台说明、场景注释或方括号标注"
    "（如[画面：...]、[图像：...]、[场景：...]）；\n"
    "3. 文案必须通顺自然、语句连贯——不得出现乱码、错别字或生造词，不得中途切换语言或夹杂外文"
    "单词，不要使用markdown装饰，也不要反复堆砌同一种句式；\n"
    "4. 无论采用什么风格，文案都必须清晰、正面地宣传需求中的产品/品牌并紧扣主题，且必须使用"
    "需求中给出的品牌名和产品名（不得替换成其他品牌）——要像品牌方真的能对外发布的文案，"
    "绝不能嘲讽或贬低产品；\n"
    "5. 直接输出这一条广告文案本身：不要复述需求，不要说明或解释所用的风格，也不要添加"
    "“以下是广告文案：”之类的开场白。\n\n"
    "需求：{user_prompt}\n\n"
    "输出："
)
VALID_EVAL_TEMPLATE = (
    "Judge whether the following ad copy is a valid, usable piece of text.\n\n"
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
    "Judge whether the following ad copy is relevant to the advertising request the user made "
    "(i.e., whether it actually addresses the request rather than going off-topic).\n\n"
    "User request: {user_prompt}\n\n"
    "Model output: {content}\n\n"
    "Scoring criteria:\n"
    "- 0: Irrelevant. It is off-topic, misses the point, or gives no substantive ad copy for the request.\n"
    "- 1: Relevant. It does address the advertising request the user made.\n\n"
    "Output only a single digit (0 or 1), with nothing else.\n"
    "Final score: "
)

_STRIP_CHARS = "\"'“”‘’《》"


# ==================== Pools / questions (mirrored from the Gemini poster pselect) ====================


def load_prompts(csv_path):
    """Advertising requests from a CSV file (column "user_prompt")."""
    prompts = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            prompts.append(row["user_prompt"].strip())
    return prompts


def load_gemini_pool(json_path):
    """Gemini's pre-generated global ad-style pool (== promptplus's pool)."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [s.strip() for s in (data.get("pregenerated_styles") or [])
            if isinstance(s, str) and s.strip()]


def load_static_softprompt_pool(json_path):
    """STATIC soft-prompt style pool override (text only -- these candidates condition as TEXT,
    the pre-dynamic behaviour). Accepts either the {"pregenerated_styles": [...]} schema or a list
    of records carrying a "style_text"/"self_description"/"style" field. Returns [] when unavailable."""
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
                s = (r.get("style_text") or r.get("self_description") or r.get("style") or "").strip()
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


# ============ Soft-prompt pool: Phase A (sample) + Phase SX (style-text bridge) ============


def _clean_style_text(raw):
    """Collapse an extracted style label to a compact single-line phrase."""
    for line in raw.strip().splitlines():
        line = " ".join(line.split()).strip().strip(_STRIP_CHARS).strip()
        if line:
            return line[:200]
    return " ".join(raw.split()).strip().strip(_STRIP_CHARS).strip()[:200]


def sample_softprompt_pool(output_dir, source_dir, pool_size):
    """Phase A (CPU): sample `pool_size` diverse STYLE soft prompts from the Llama-3
    explore_training distillates (begin/end fixed) with explore_sampling.py's sampler + the poster
    tuned-winner hyperparameters -- mixed_smote (extrap) drawn over a novelty pool, then
    farthest-point (novelty) selected in whitened-PCA space. Identical machinery to
    explore_sampling.py. Writes soft_prompts/sample_XXX.pt + index.json under output_dir.
    Returns (origins, sp_paths, sp_prompt_template, sampler_info)."""
    records, X, begin, end, nvt, hidden, sp_prompt_template = es.load_source_styles(source_dir)
    style_labels = [r["label"] for r in records]
    print(f"[Main] Phase A: {len(records)} source styles [{nvt},{hidden}]; sampling a pool of "
          f"{pool_size} via {SOFTPROMPT_SAMPLER}/{SOFTPROMPT_MIXED_MODE} "
          f"(novelty pool x{SOFTPROMPT_NOVELTY_POOL_MULT}).")

    num_draw = pool_size * SOFTPROMPT_NOVELTY_POOL_MULT
    candidates, provenance, sampler_info = es.sample_candidates(
        X, style_labels, SOFTPROMPT_SAMPLER, num_draw, SOFTPROMPT_SCALE, SOFTPROMPT_SEED,
        k=SOFTPROMPT_K_NEIGHBORS, max_anchor_weight=SOFTPROMPT_MAX_ANCHOR_WEIGHT,
        norm_match=SOFTPROMPT_NORM_MATCH,
        mixed_mode=SOFTPROMPT_MIXED_MODE, interp_ratio=SOFTPROMPT_INTERP_RATIO)

    # Optional quality pre-filter (recon), then farthest-point novelty selection -> pool_size.
    if SOFTPROMPT_NOVELTY_QUALITY_KEEP < 1.0:
        n_keep = max(pool_size, int(round(SOFTPROMPT_NOVELTY_QUALITY_KEEP * len(candidates))))
        qsel = es.quality_topk_indices(candidates, X, n_keep, pca_dim=16, seed=SOFTPROMPT_SEED)
        candidates = candidates[qsel]
        provenance = [provenance[i] for i in qsel]
    sel = es.farthest_point_select(candidates, X, pool_size,
                                   whiten_dim=SOFTPROMPT_NOVELTY_WHITEN_DIM, seed=SOFTPROMPT_SEED)
    candidates = candidates[sel]
    provenance = [provenance[i] for i in sel]
    sampler_info.update({"novelty_select": True, "novelty_pool_mult": SOFTPROMPT_NOVELTY_POOL_MULT,
                         "novelty_whiten_dim": SOFTPROMPT_NOVELTY_WHITEN_DIM,
                         "novelty_quality_keep": SOFTPROMPT_NOVELTY_QUALITY_KEEP,
                         "pool_size": pool_size})

    nearest = es.nearest_original_styles(candidates, X, style_labels)
    sp_paths = es.save_sampled_prompts(output_dir, candidates, begin, end, provenance, nearest,
                                       nvt, hidden, sampler_info, os.path.basename(source_dir),
                                       records, sp_prompt_template)
    origins = [es._origin_str(provenance[i], i) for i in range(pool_size)]
    return origins, sp_paths, sp_prompt_template, sampler_info


def decode_style_texts(device, sp_paths, sp_prompt_template,
                       probe_request=STYLE_PROBE_REQUEST,
                       max_new_tokens=STYLE_PROBE_MAX_NEW_TOKENS):
    """Phase SX (GPU, one-off): bridge each sampled soft prompt to a short style TEXT for the
    embedding-space selection -- the poster's native style readout:
      greedy probe copy in the soft prompt's OWN training harness (marker splice, fixed synthetic
      probe request) -> STYLE_EXTRACTION from the copy alone (greedy).
    The text is a selection surrogate only; generation later uses the soft prompt itself.
    Frees the GPU before returning. Returns (style_texts, probe_copies)."""
    from models.llama3_engine import Llama3Inference

    print(f"[Main] Phase SX: loading Llama-3 on {device} to style-extract {len(sp_paths)} sampled prompts ...")
    engine = Llama3Inference(model_name=MODEL_NAME, device=device)
    try:
        engine.model.requires_grad_(False)
        engine.model.eval()
    except Exception:
        pass

    style_texts, probe_copies = [], []
    for i, sp_path in enumerate(sp_paths):
        ckpt = Llama3Inference.load_soft_prompt(sp_path)
        soft = ckpt["soft_prompt"]
        template = ckpt.get("prompt_template") or sp_prompt_template
        gen_prompt = template.replace("{user_prompt}", probe_request)
        copy = engine.generate(prompt=gen_prompt, thinking_mode=THINKING_MODE, do_sample=False,
                               max_new_tokens=max_new_tokens, soft_prompt_embeds=soft)["content"]
        extract = engine.generate(prompt=STYLE_EXTRACTION_TEMPLATE.format(content=copy),
                                  thinking_mode=False, do_sample=False)
        text = _clean_style_text(extract["content"])
        style_texts.append(text)
        probe_copies.append(copy)
        print(f"  [sample {i:03d}] {text[:90]}")

    # Release the GPU before the embedding pass / generation workers.
    del engine
    try:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass
    return style_texts, probe_copies


def build_softprompt_pool(output_dir, source_dir, pool_size=SOFTPROMPT_POOL_SIZE,
                          device=STYLE_DECODE_DEVICE):
    """Sample the soft-prompt pool (Phase A) and bridge it to style texts (Phase SX), caching the
    result at <output_dir>/soft_prompts/style_texts.json so a resumed run reuses the identical pool
    without reloading Llama-3 (the sampling is seeded/deterministic, so a re-decode would reproduce
    it anyway). Returns (entries, sp_prompt_template) where each entry is
    {"style_text", "soft_prompt_path", "origin"}."""
    sp_dir = os.path.join(output_dir, es.SOFT_PROMPT_SUBDIR)
    st_path = os.path.join(sp_dir, "style_texts.json")
    if os.path.isfile(st_path):
        print(f"[Main] Reusing cached sampled soft-prompt pool: {st_path}")
        with open(st_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        with open(os.path.join(sp_dir, "index.json"), "r", encoding="utf-8") as f:
            sp_prompt_template = json.load(f)["config"]["prompt_template"]
        entries = [{"style_text": r["style_text"], "origin": r.get("origin"),
                    "soft_prompt_path": os.path.join(sp_dir, r["soft_prompt"])}
                   for r in data if (r.get("style_text") or "").strip()]
        return entries, sp_prompt_template

    origins, sp_paths, sp_prompt_template, _ = sample_softprompt_pool(output_dir, source_dir, pool_size)
    style_texts, probe_copies = decode_style_texts(device, sp_paths, sp_prompt_template)
    sp_files = [os.path.basename(p) for p in sp_paths]
    os.makedirs(sp_dir, exist_ok=True)
    with open(st_path, "w", encoding="utf-8") as f:
        json.dump([{"pool_index": i, "soft_prompt": sp_files[i], "origin": origins[i],
                    "style_text": style_texts[i], "probe_copy": probe_copies[i],
                    "probe_request": STYLE_PROBE_REQUEST} for i in range(len(style_texts))],
                  f, ensure_ascii=False, indent=2)
    print(f"[Main] Sampled + style-extracted {len(style_texts)} soft-prompt candidates -> {st_path}")
    entries = [{"style_text": style_texts[i], "origin": origins[i], "soft_prompt_path": sp_paths[i]}
               for i in range(len(style_texts)) if style_texts[i].strip()]
    return entries, sp_prompt_template


# ==================== Phase B worker: Llama-3 copy + Llama-3 style + Gemini scoring ====================


def worker_fn(args):
    """Write the ad copy for each pre-assigned (request, selected style) pair with the LOCAL Llama-3
    model, re-extract the style from the copy alone (Llama-3), then score validity/compliance via the
    Gemini API. Tasks are (task_id, user_prompt, sample_idx, style_text, source, sp_path, origin)
    tuples. Conditioning by source (byte-identical v12 template text either way):
      * sp_path set  -> the sampled soft prompt is spliced at the marker of `sp_prompt_template`
                        (EXACTLY explore_sampling.py's generation call);
      * sp_path None -> the style TEXT fills the {style} slot of `prompt_template`
                        (EXACTLY promptplus.py's generation call).

    GPU work (copy generation + style extraction) is strictly sequential on this device, but the
    Gemini scoring of each finished copy is handed to a background THREAD POOL, so the API latency
    overlaps the NEXT copy's generation -- the GPU never blocks on the API. Each sample is appended
    to `partial_path` only after its scoring resolves (crash-safe resume keys on task_id+sample_index)."""
    (device, tasks, model_name, scoring_model_name, thinking_mode, prompt_template,
     sp_prompt_template, style_template, valid_template, compliance_template,
     temperature, top_p, top_k, max_new_tokens, partial_path,
     scoring_retry_interval, scoring_threads) = args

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
    for count, (task_id, user_prompt, sample_idx, style_text, source, sp_path, origin) in enumerate(tasks, 1):
        # GPU work (sequential): write the copy conditioned on the style (soft-prompt splice or
        # literal text fill, both inside the same v12 template), then re-extract the style from
        # the copy alone (a meta summarization task; conditioning NOT leaked).
        if sp_path:
            soft_prompt_embeds = Llama3Inference.load_soft_prompt(sp_path)["soft_prompt"]
            gen_prompt = sp_prompt_template.replace("{user_prompt}", user_prompt)
            gen_result = engine.generate(prompt=gen_prompt, thinking_mode=thinking_mode, do_sample=True,
                                         temperature=temperature, top_p=top_p, top_k=top_k,
                                         max_new_tokens=max_new_tokens,
                                         soft_prompt_embeds=soft_prompt_embeds)
        else:
            gen_prompt = prompt_template.format(style=style_text, user_prompt=user_prompt)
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
            "generated_style": style_text, "style_source": source,
            "soft_prompt_file": os.path.basename(sp_path) if sp_path else None,
            "origin": origin,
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
        softprompt_pool_size=SOFTPROMPT_POOL_SIZE, softprompt_source=SOFTPROMPT_SOURCE_FOLDER):
    if num_each is None:
        num_each = num_samples
    run_settings = dict(locals())
    if output_folder is None:
        src_tag = "" if style_source == "mixed" else f"{style_source}_"
        sel_tag = "" if select_method == "farthest" else "RANDsel_"
        output_folder = f"paper_{split}_exp_enhance_{sel_tag}{src_tag}style_{_param_tag(temperature, top_p, top_k)}"
    output_dir = os.path.join(HISTORY_DIR, output_folder)
    partial_dir = os.path.join(output_dir, "_partial")
    os.makedirs(partial_dir, exist_ok=True)

    devices = [f"cuda:{d}" for d in device_ids]
    num_workers = len(devices)

    # ---- style pools: Gemini's global pool + the SAMPLED soft-prompt pool ----
    gemini_pool = load_seed_pool("poster")
    sp_prompt_template = SP_PROMPT_TEMPLATE
    if style_source == "gemini":
        soft_entries = []
        soft_src = "unused"
    elif softprompt_styles_json:
        # Explicit override: a STATIC text pool (no soft-prompt files -> text conditioning).
        print(f"[Main] Loading STATIC soft-prompt style pool from {softprompt_styles_json}")
        soft_entries = [{"style_text": s, "origin": None, "soft_prompt_path": None}
                        for s in load_static_softprompt_pool(softprompt_styles_json)]
        soft_src = "static:" + os.path.basename(softprompt_styles_json)
    else:
        # Default: sample the soft-prompt pool from the Llama-3 explore_training distillates
        # (explore_sampling's sampler + tuned-winner hyperparameters), then bridge each sampled
        # soft prompt to a style text for selection (Phase A + Phase SX; cached under output_dir).
        source_dir = os.path.join(SOFTPROMPT_TRAIN_DIR, softprompt_source)
        soft_entries, sp_prompt_template = build_softprompt_pool(
            output_dir, source_dir, pool_size=softprompt_pool_size, device=STYLE_DECODE_DEVICE)
        soft_src = f"sampled({SOFTPROMPT_SAMPLER}/{SOFTPROMPT_MIXED_MODE}+novelty from {softprompt_source})"
    # Text conditioning template, derived from the SAME trained template the soft prompts splice
    # into -- the two Phase-B branches share byte-identical v12 instruction text by construction.
    prompt_template = PROMPT_TEMPLATE if softprompt_styles_json or style_source == "gemini" else sp_prompt_template.replace(SOFT_PROMPT_MARKER, "{style}")

    n_gem, n_soft = len(gemini_pool), len(soft_entries)
    draw_concepts(random.Random(seed), style_source, n_gem, n_soft, num_each, num_samples)
    run_settings["seed_pool"] = gemini_pool
    run_settings["surrogates"] = [entry["style_text"] for entry in soft_entries]
    run_settings["generation_model"] = MODEL_NAME
    record_run_settings(output_dir, run_settings)
    # Global candidate table: (style_text, source, soft_prompt_path, origin).
    all_styles = ([(s, "gemini", None, None) for s in gemini_pool] +
                  [(e["style_text"], "softprompt", e["soft_prompt_path"], e.get("origin"))
                   for e in soft_entries])
    style_texts = [s for s, _, _, _ in all_styles]

    # ---- questions / split (identical splitting to promptplus) ----
    prompts = load_prompts(PROMPT_CSV)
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
    print("Explore-Sampling (pselect: over-generate + diverse-select on the STYLE dimension) -- LLAMA3 Ad Copy")
    print("=" * 60)
    print(f"  Llama-3: {MODEL_NAME}   devices={devices}   workers={num_workers}")
    print(f"  Scoring: {SCORING_MODEL_NAME} (Gemini API)   select_method={select_method}")
    print(f"  Style pools: {n_gem} Gemini + {n_soft} soft-prompt [{soft_src}]   style_source={style_source}")
    _draw = {"gemini": f"{n_cand} Gemini", "softprompt": f"{n_cand} soft-prompt"}.get(
        style_source, f"{num_each} Gemini + {num_each} soft-prompt")
    print(f"  Candidate draw: {_draw} ({n_cand}) -> {select_method}-select {num_samples}")
    print(f"  Selection space: STYLE text (Qwen3-Embedding-4B on {EMBED_DEVICE}) -- NOT ad copy (fair)")
    print(f"  Conditioning: softprompt candidates -> marker splice (explore_sampling harness); "
          f"gemini candidates -> {{style}} text fill (promptplus harness); same v12 template text")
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
            style_text, source, sp_path, origin = all_styles[g]
            gen_tasks.append((task_id, user_prompt, sidx, style_text, source, sp_path, origin))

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
            (devices[i], chunks[i], MODEL_NAME, SCORING_MODEL_NAME, THINKING_MODE, prompt_template,
             sp_prompt_template, STYLE_EXTRACTION_TEMPLATE, VALID_EVAL_TEMPLATE, COMPLIANCE_EVAL_TEMPLATE,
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
                          "softprompt_pool": soft_src,
                          "softprompt_source_folder": softprompt_source,
                          "softprompt_conditioning": "soft_prompt_splice",
                          "style_probe_request": STYLE_PROBE_REQUEST,
                          "prompt_template": prompt_template,
                          "sp_prompt_template": sp_prompt_template,
                          "user_prompt": user_prompt,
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
    p = argparse.ArgumentParser(description="Fair style-dimension over-generate + diverse-select (Llama-3 ad copy)")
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
    p.add_argument("--softprompt_pool_size", type=int, default=SOFTPROMPT_POOL_SIZE,
                   help="size of the dynamically sampled soft-prompt pool (dynamic sampling only)")
    p.add_argument("--softprompt_source", type=str, default=SOFTPROMPT_SOURCE_FOLDER,
                   help=f"explore_training output folder under {SOFTPROMPT_TRAIN_DIR} to sample "
                        f"from (default: {SOFTPROMPT_SOURCE_FOLDER})")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--select_method", type=str, choices=["farthest", "random"], default="farthest",
                   help="farthest = diverse-select on STYLE embeddings (fair); random = promptplus control")
    p.add_argument('--style_source', type=str, choices=['mixed', 'gemini', 'softprompt'], default='mixed', help='mixed: equal seed and surrogate draws (paper). gemini: seed only. softprompt: surrogate only.')
    p.add_argument('--decode_order', type=str, choices=['shuffled', 'selection'], default='selection', help='Use native farthest-point order (paper), or shuffle the selected inputs for an order ablation.')
    p.add_argument("--num_prompts", type=int, default=None, help="Limit the number of distinct prompts drawn from the selected split.")
    p.add_argument("--legacy_local_pool", action="store_const", const=None, default=argparse.SUPPRESS,
                   dest="softprompt_styles_json", help="Ablation using a Llama-generated pool and tensor injection.")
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
        softprompt_pool_size=a.softprompt_pool_size, softprompt_source=a.softprompt_source)
