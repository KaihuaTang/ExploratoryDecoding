"""Generate ad-style-conditioned (request, copy) pairs with the local Llama-3-8B model.

Styles   : data/raw/poster_creative_prompts_styles.json  (`pregenerated_styles`)
Requests : data/raw/poster_creative_prompts_bi.csv           (column "user_prompt")
Output   : data/processed/llama3_poster_pairs.json
Cache    : data/processed/llama3_poster_pairs.cache/ (one file per generation)

For each style, sample requests and generate one response per request with the
Table 9 conditioning template. The instruction, seed label, and request form one
user message, as in prototype training. The default uses one GPU. For parallel
generation, pass multiple GPU IDs to --devices.

CACHE + RESUME (so a crash never wastes hours of generation):
  Every successful generation is written immediately to its own cache file,
      <cache_dir>/style_<sidx:03d>/r_<ridx:03d>.json
  keyed by (style_index, request_index). Writes are atomic (a temp file is fsync'd and then
  os.replace'd into place), so an interrupted write never leaves a corrupt cache entry, and
  distinct tasks never contend (each owns a path). On a re-run the per-style request selection is
  reproduced from the same seed, already-cached (style, request) pairs are skipped, and only the
  missing ones are generated. The final JSON is consolidated from the cache, unifying old and new
  work. Use --fresh to clear the cache and regenerate from scratch. Failed or empty generations
  are NOT cached, so they are retried on the next resume.

Output schema (list of dicts, one per style):
    {
        "style_index": <int>,
        "style":       <ad style string>,
        "qa_pairs":    [{"user_prompt": <str>, "content": <str>}, ...]   # up to N per style
    }

Usage:
    # full run (100 styles x 99 requests = 9,900 generations)
    python explore_preprocess.py --devices 0 1 2 3 4 5 6 7

    # interrupted? just run the SAME command again -- it resumes from the cache.

    # quick smoke test on a subset
    python explore_preprocess.py \
        --limit_styles 2 --num_requests 5 --devices 1 \
        --output /tmp/preview_style_pairs.json

    # ignore any existing cache and start over
    python explore_preprocess.py --devices 0 1 2 3 --fresh
"""

import argparse
import csv
import json
import os
import random
import shutil
import sys
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

# This file lives at scripts/poster/, two levels below the repo root. Put the repo root on
# sys.path so `import models` resolves and the shared data/ dir is found, exactly as the
# root-level scripts do.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir, os.pardir))
for _p in (_PROJECT_ROOT, _SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.paper_config import LLAMA_MODEL, DIALOGUES_PER_CONCEPT, load_seed_pool, processed_pairs
from models.paper_prompts import CONDITIONED_PROMPTS

# ==================== Configuration ====================
MODEL_NAME = LLAMA_MODEL
# 2026-07-03 (user decision, mirrors promptplus.py): all-English style pool (_en.json); the user
# prompts stay bilingual (bi.csv) while all copy/styles are English.
STYLE_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "poster_creative_prompts_styles.json")
REQUEST_CSV = os.path.join(_PROJECT_ROOT, "data", "raw", "poster_creative_prompts_bi.csv")
DST = str(processed_pairs("llama3", "poster"))

DEFAULT_DEVICES = [0]
NUM_REQUESTS = DIALOGUES_PER_CONCEPT  # Training adds the identity probe.
THINKING_MODE = False        # concise ad copy (matches promptplus.py)
# Sampling params mirror promptplus.py's copy step; override on the CLI if you want more faithful
# (lower-temperature) copies for this dataset.
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 100
MAX_NEW_TOKENS = 2048
SEED = 42                    # deterministic per-style request selection

PROMPT_TEMPLATE = CONDITIONED_PROMPTS["poster"]


# ==================== Cache helpers ====================
# One file per generation, keyed by (style_index, request_index). This is lock-free across worker
# processes (distinct tasks -> distinct paths) and independent of how tasks are sharded across
# GPUs, so resume works even if the device set changes between runs.


def _cache_record_path(cache_dir, style_index, request_index):
    return os.path.join(cache_dir, f"style_{style_index:03d}", f"r_{request_index:03d}.json")


def _write_cache_record(path, record):
    """Atomically persist one (request, copy) record: write a temp file, fsync it, then
    os.replace it into place (atomic on POSIX). An interrupted write leaves only a stray .tmp,
    never a half-written cache entry."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_cache_record(path):
    """Return the parsed record dict, or None if the file is missing/corrupt."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, ValueError):
        return None


def _cached_content(cache_dir, style_index, request_index, user_prompt):
    """Return the cached non-empty copy for (style_index, request_index) iff a valid record exists
    AND its stored request still matches `user_prompt` (guards against seed/pool drift). Otherwise
    None -> the task must be (re)generated."""
    rec = _read_cache_record(_cache_record_path(cache_dir, style_index, request_index))
    if rec is None:
        return None
    if rec.get("user_prompt") != user_prompt:
        return None
    content = rec.get("content") or ""
    return content if content.strip() else None


# ==================== Worker Function ====================


def worker_fn(args):
    """Run in a separate process: load Llama-3-8B on the assigned GPU, then write a piece of ad copy
    for each (style, request) task from a single combined user prompt (style + request, no system
    prompt -- matching explore_training / explore_sampling), writing every successful generation
    straight to the cache.

    Tasks are (style_index, style, request_index, user_prompt) tuples. Returns a small status dict
    (counts); the actual data lives in the cache files.
    """
    (device, project_root, cache_dir, tasks, model_name, thinking_mode,
     prompt_template, temperature, top_p, top_k, max_new_tokens, seed) = args

    # Ensure the repo root is importable in the spawned subprocess.
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from models.llama3_engine import Llama3Inference

    print(f"[Worker {device}] Loading model on {device} for {len(tasks)} tasks...")
    engine = Llama3Inference(model_name=model_name, device=device)
    print(f"[Worker {device}] Model loaded. Starting inference...")

    import torch
    done = 0
    failed = 0
    for count, (style_index, style, request_index, user_prompt) in enumerate(tasks, 1):
        if count % 20 == 1 or count == len(tasks):
            print(f"[Worker {device}] [{count}/{len(tasks)}] style {style_index}, "
                  f"r {request_index} (done={done}, failed={failed})")

        torch.manual_seed(seed + style_index * 100_000 + request_index)
        gen_prompt = prompt_template.format(style=style, user_prompt=user_prompt)
        try:
            gen_result = engine.generate(
                prompt=gen_prompt, thinking_mode=thinking_mode, do_sample=True,
                temperature=temperature, top_p=top_p, top_k=top_k,
                max_new_tokens=max_new_tokens,
            )
            content = gen_result["content"]
        except Exception as e:
            # One bad generation must not kill the worker's whole chunk. Not cached
            # -> retried on the next resume.
            print(f"[Worker {device}]   generation failed (style {style_index}, "
                  f"r {request_index}): {type(e).__name__}: {e}")
            failed += 1
            continue

        if not content or not content.strip():
            # Degenerate empty output: treat as a soft failure, don't cache, retry later.
            print(f"[Worker {device}]   empty output (style {style_index}, r {request_index}); not caching.")
            failed += 1
            continue

        record = {
            "style_index": style_index,
            "request_index": request_index,
            "user_prompt": user_prompt,
            "content": content,
        }
        try:
            _write_cache_record(_cache_record_path(cache_dir, style_index, request_index), record)
            done += 1
        except Exception as e:
            print(f"[Worker {device}]   cache write failed (style {style_index}, "
                  f"r {request_index}): {type(e).__name__}: {e}")
            failed += 1

    print(f"[Worker {device}] Done. Cached {done} new (request, copy) pairs ({failed} failed).")
    return {"device": device, "done": done, "failed": failed}


# ==================== Main Logic ====================


def load_styles(json_path):
    """Load the ad-style strings from poster_creative_prompts_styles.json
    ({"pregenerated_styles_count": N, "pregenerated_styles": [...]})."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    styles = [str(s).strip() for s in (data.get("pregenerated_styles") or []) if str(s).strip()]
    if not styles:
        raise ValueError(f"No `pregenerated_styles` found in {json_path}")
    return styles


def load_requests(csv_path):
    """Load the advertising request pool from a CSV file (column "user_prompt")."""
    requests = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            req = (row.get("user_prompt") or "").strip()
            if req:
                requests.append(req)
    if not requests:
        raise ValueError(f"No `user_prompt` rows found in {csv_path}")
    return requests


def build_selections(styles, requests, k, seed):
    """For each style, deterministically draw its k requests. The RNG is seeded once and consumed
    in style order, so the whole selection is reproducible across runs -- this is what makes
    (style_index, request_index) a stable cache key across resumes. Returns a list
    (len == len(styles)) of request lists."""
    rng = random.Random(seed)
    return [rng.sample(requests, k) for _ in styles]


def consolidate(styles, selections, cache_dir, output_path):
    """Assemble poster_creative_style_pairs.json from whatever is currently in the cache.
    Returns (total_pairs, missing). Written atomically so a crash mid-write cannot corrupt an
    existing good output."""
    output = []
    total_pairs = 0
    missing = 0
    for sidx, style in enumerate(styles):
        pairs = []
        for ridx, user_prompt in enumerate(selections[sidx]):
            content = _cached_content(cache_dir, sidx, ridx, user_prompt)
            if content is None:
                missing += 1
                continue
            pairs.append({"user_prompt": user_prompt, "content": content})
        total_pairs += len(pairs)
        output.append({"style_index": sidx, "style": style, "qa_pairs": pairs})

    if missing:
        raise RuntimeError(f"{missing} dialogues are missing. Rerun to resume from the saved cache.")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp = output_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, output_path)
    return total_pairs, missing


def main():
    ap = argparse.ArgumentParser(
        description="Generate ad-style-conditioned (request, copy) pairs with the local Llama-3-8B "
                    "(multi-GPU, cached/resumable).")
    ap.add_argument("--devices", type=int, nargs="+", default=DEFAULT_DEVICES,
                    help="GPU device IDs, e.g. --devices 1 2 3 4 5 6 7")
    ap.add_argument("--num_requests", type=int, default=NUM_REQUESTS,
                    help=f"Requests sampled per style (default: {NUM_REQUESTS}).")
    ap.add_argument("--limit_styles", type=int, default=None,
                    help="Only process the first N styles (for validation).")
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--top_p", type=float, default=DEFAULT_TOP_P)
    ap.add_argument("--top_k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--seed", type=int, default=SEED,
                    help="Seed for the per-style random request selection "
                         "(keep it constant across resumes so the cache keys line up).")
    ap.add_argument("--output", default=DST, help="Output JSON path.")
    ap.add_argument("--cache_dir", default=None,
                    help="Cache directory (default: <output without extension>.cache).")
    ap.add_argument("--fresh", action="store_true",
                    help="Clear the cache and regenerate everything from scratch.")
    args = ap.parse_args()

    styles = load_seed_pool("poster")
    requests = load_requests(REQUEST_CSV)
    if args.limit_styles is not None and args.limit_styles > len(styles):
        styles = load_styles(STYLE_JSON)  # Explicit expanded-pool experiment.
    if args.limit_styles is not None:
        styles = styles[: args.limit_styles]

    # Cap the per-style sample at the pool size (sampling WITHOUT replacement so a style never gets
    # the same request twice).
    k = min(args.num_requests, len(requests))
    if k < args.num_requests:
        print(f"WARNING: only {len(requests)} requests available; sampling {k} per "
              f"style instead of {args.num_requests}.")

    cache_dir = args.cache_dir or (os.path.splitext(args.output)[0] + ".cache")
    if args.fresh and os.path.isdir(cache_dir):
        print(f"--fresh: clearing cache at {cache_dir}")
        shutil.rmtree(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    devices = [f"cuda:{d}" for d in args.devices]
    num_workers = len(devices)

    # Deterministic per-style request selection (stable cache key across resumes).
    selections = build_selections(styles, requests, k, args.seed)

    # Build the pending task list, skipping anything already cached. The (sidx, ridx) cache key is
    # reproducible because `selections` is seed-deterministic.
    all_pending = []
    already_cached = 0
    for sidx, style in enumerate(styles):
        for ridx, user_prompt in enumerate(selections[sidx]):
            if _cached_content(cache_dir, sidx, ridx, user_prompt) is not None:
                already_cached += 1
                continue
            all_pending.append((sidx, style, ridx, user_prompt))

    total_tasks = len(styles) * k

    print("=" * 60)
    print("Ad-style-conditioned (request, copy) generation - Multi-GPU (cached/resumable)")
    print("=" * 60)
    print(f"  Model            : {MODEL_NAME}")
    print(f"  Devices          : {devices}")
    print(f"  Styles           : {len(styles)}")
    print(f"  Requests/style   : {k}")
    print(f"  Total tasks      : {total_tasks}")
    print(f"  Already cached   : {already_cached}  (resumed)")
    print(f"  Pending          : {len(all_pending)}  (~{len(all_pending) // max(num_workers, 1)} per worker)")
    print(f"  Thinking mode    : {THINKING_MODE}")
    print(f"  Sampling         : do_sample=True, T={args.temperature}, top_p={args.top_p}, top_k={args.top_k}")
    print(f"  Max new tokens   : {args.max_new_tokens}")
    print(f"  Seed             : {args.seed}")
    print(f"  Cache dir        : {cache_dir}")
    print(f"  Output           : {args.output}")
    print("=" * 60)

    if all_pending:
        # Distribute pending tasks evenly across workers (round-robin).
        chunks = [[] for _ in range(num_workers)]
        for i, task in enumerate(all_pending):
            chunks[i % num_workers].append(task)

        worker_args = [
            (devices[i], _PROJECT_ROOT, cache_dir, chunks[i], MODEL_NAME, THINKING_MODE,
             PROMPT_TEMPLATE, args.temperature, args.top_p, args.top_k, args.max_new_tokens, args.seed)
            for i in range(num_workers)
        ]

        # Launch workers with spawn to avoid CUDA fork issues.
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as executor:
            futures = {executor.submit(worker_fn, arg): arg[0] for arg in worker_args}
            for future in as_completed(futures):
                device_name = futures[future]
                try:
                    status = future.result()
                    print(f"[Main] Worker {device_name}: cached {status['done']} new "
                          f"({status['failed']} failed).")
                except Exception as e:
                    # The worker's already-cached generations survive on disk; a
                    # re-run resumes the rest.
                    print(f"[Main] Worker {device_name} failed with error: {e}")
                    import traceback
                    traceback.print_exc()
    else:
        print("[Main] Nothing pending -- everything is already cached. Consolidating.")

    # Consolidate the full dataset from the cache (old + newly generated).
    total_pairs, missing = consolidate(styles, selections, cache_dir, args.output)

    print("\n" + "=" * 60)
    print("(request, copy) generation complete!")
    print(f"  Styles written   : {len(styles)}")
    print(f"  Total pairs      : {total_pairs} / {total_tasks}")
    print(f"  Missing pairs    : {missing}")
    print(f"  Cache dir        : {cache_dir}")
    print(f"  Output written to: {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
