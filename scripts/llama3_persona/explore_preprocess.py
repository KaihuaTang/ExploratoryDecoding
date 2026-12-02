"""Generate persona-conditioned Q&A pairs with the local Llama-3-8B model.

Personas : data/raw/persona-descriptions.json  (`pregenerated_personas`; this file
           was formerly named persona-styles.json / key `pregenerated_styles`)
Questions: data/raw/persona-interview-questions.json  (flat list of question strings)
Output   : data/processed/llama3_persona_pairs.json
Cache    : data/processed/llama3_persona_pairs.cache/ (one file per generation)

For each persona we randomly sample N questions from the question pool and answer
each one with the persona injected as the SYSTEM PROMPT -- the same
persona-as-system-prompt mechanism baseprompt.py uses for its answer step
(Step 1), minus baseprompt's persona *sampling*, style extraction, and quality
scoring (here the persona is given and we only want the raw Q&A).

Inference runs on the local Llama-3-8B across multiple GPUs via a spawn-based
ProcessPoolExecutor, exactly like baseprompt.py: each worker loads its own model
copy on its assigned GPU and processes a round-robin slice of the (persona,
question) tasks. The persona description is English, but answers follow the
QUESTION's language (zh/en/fr all occur) -- enforced by the system prompt.

CACHE + RESUME (so a crash never wastes hours of generation):
  Every successful generation is written immediately to its own cache file,
      <cache_dir>/persona_<pidx:03d>/q_<qidx:03d>.json
  keyed by (persona_index, question_index). Writes are atomic (a temp file is
  fsync'd and then os.replace'd into place), so an interrupted write never leaves
  a corrupt cache entry, and distinct tasks never contend (each owns a path).
  On a re-run the per-persona question selection is reproduced from the same seed,
  already-cached (persona, question) pairs are skipped, and only the missing ones
  are generated. The final JSON is consolidated from the cache, unifying old and
  new work. Use --fresh to clear the cache and regenerate from scratch. Failed or
  empty generations are NOT cached, so they are retried on the next resume.

Output schema (list of dicts, one per persona):
    {
        "persona_index": <int>,
        "description":   <persona description string>,
        "qa_pairs":      [{"question": <str>, "answer": <str>}, ...]   # up to N per persona
    }

Usage:
    # full run (100 personas x 99 questions = 9,900 generations)
    python explore_preprocess.py --devices 0 1 2 3 4 5 6 7

    # interrupted? just run the SAME command again -- it resumes from the cache.

    # quick smoke test on a subset
    python explore_preprocess.py \
        --limit_personas 2 --num_questions 5 --devices 1 \
        --output /tmp/preview_qa.json

    # ignore any existing cache and start over
    python explore_preprocess.py --devices 0 1 2 3 --fresh
"""

import argparse
import json
import os
import random
import shutil
import sys
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

# This file lives at scripts/llama3_persona/, two levels below the repo root; go up two levels so
# `import models` and the repo-root data/ and _history_llama3_persona/ resolve regardless of the cwd.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.paper_config import LLAMA_MODEL, DIALOGUES_PER_CONCEPT, load_seed_pool, processed_pairs
from models.paper_prompts import CONDITIONED_PROMPTS

# ==================== Configuration ====================
MODEL_NAME = LLAMA_MODEL
PERSONA_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "persona-descriptions.json")
QUESTION_JSON = os.path.join(_PROJECT_ROOT, "data", "raw", "persona-interview-questions.json")
DST = str(processed_pairs("llama3", "persona"))

DEFAULT_DEVICES = [0]
NUM_QUESTIONS = DIALOGUES_PER_CONCEPT  # Training adds the identity probe.
THINKING_MODE = False        # concise persona answers (matches baseprompt.py)
# Sampling params mirror baseprompt.py's answer step; override on the CLI if you
# want more faithful (lower-temperature) answers for this dataset.
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 100
MAX_NEW_TOKENS = 2048
SEED = 42                    # deterministic per-persona question selection

SYSTEM_PROMPT = CONDITIONED_PROMPTS["persona"]


# ==================== Cache helpers ====================
# One file per generation, keyed by (persona_index, question_index). This is
# lock-free across worker processes (distinct tasks -> distinct paths) and
# independent of how tasks are sharded across GPUs, so resume works even if the
# device set changes between runs.


def _cache_record_path(cache_dir, persona_index, question_index):
    return os.path.join(cache_dir, f"persona_{persona_index:03d}", f"q_{question_index:03d}.json")


def _write_cache_record(path, record):
    """Atomically persist one Q&A record: write a temp file, fsync it, then
    os.replace it into place (atomic on POSIX). An interrupted write leaves only a
    stray .tmp, never a half-written cache entry."""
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


def _cached_answer(cache_dir, persona_index, question_index, question):
    """Return the cached non-empty answer for (persona_index, question_index) iff a
    valid record exists AND its stored question still matches `question` (guards
    against seed/pool drift). Otherwise None -> the task must be (re)generated."""
    rec = _read_cache_record(_cache_record_path(cache_dir, persona_index, question_index))
    if rec is None:
        return None
    if rec.get("question") != question:
        return None
    answer = rec.get("answer") or ""
    return answer if answer.strip() else None


# ==================== Worker Function ====================


def worker_fn(args):
    """Run in a separate process: load Llama-3-8B on the assigned GPU, then answer
    each (persona, question) task with the persona as the system prompt, writing
    every successful generation straight to the cache.

    Tasks are (persona_index, persona, question_index, question) tuples. Returns a
    small status dict (counts); the actual data lives in the cache files.
    """
    (device, project_root, cache_dir, tasks, model_name, thinking_mode,
     system_prompt_template, temperature, top_p, top_k, max_new_tokens, seed) = args

    # Ensure project root is importable in the spawned subprocess.
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from models.llama3_engine import Llama3Inference

    print(f"[Worker {device}] Loading model on {device} for {len(tasks)} tasks...")
    engine = Llama3Inference(model_name=model_name, device=device)
    print(f"[Worker {device}] Model loaded. Starting inference...")

    import torch
    done = 0
    failed = 0
    for count, (persona_index, persona, question_index, question) in enumerate(tasks, 1):
        if count % 20 == 1 or count == len(tasks):
            print(f"[Worker {device}] [{count}/{len(tasks)}] persona {persona_index}, "
                  f"q {question_index} (done={done}, failed={failed})")

        torch.manual_seed(seed + persona_index * 100_000 + question_index)
        persona_system_prompt = system_prompt_template.format(persona=persona)
        try:
            gen_result = engine.generate(
                prompt=question, thinking_mode=thinking_mode, do_sample=True,
                temperature=temperature, top_p=top_p, top_k=top_k,
                max_new_tokens=max_new_tokens, system_prompt=persona_system_prompt,
            )
            answer = gen_result["content"]
        except Exception as e:
            # One bad generation must not kill the worker's whole chunk. Not cached
            # -> retried on the next resume.
            print(f"[Worker {device}]   generation failed (persona {persona_index}, "
                  f"q {question_index}): {type(e).__name__}: {e}")
            failed += 1
            continue

        if not answer or not answer.strip():
            # Degenerate empty output: treat as a soft failure, don't cache, retry later.
            print(f"[Worker {device}]   empty output (persona {persona_index}, q {question_index}); not caching.")
            failed += 1
            continue

        record = {
            "persona_index": persona_index,
            "question_index": question_index,
            "question": question,
            "answer": answer,
        }
        try:
            _write_cache_record(_cache_record_path(cache_dir, persona_index, question_index), record)
            done += 1
        except Exception as e:
            print(f"[Worker {device}]   cache write failed (persona {persona_index}, "
                  f"q {question_index}): {type(e).__name__}: {e}")
            failed += 1

    print(f"[Worker {device}] Done. Cached {done} new Q&A pairs ({failed} failed).")
    return {"device": device, "done": done, "failed": failed}


# ==================== Main Logic ====================


def load_personas(json_path):
    """Load the persona description strings from persona-descriptions.json
    ({"pregenerated_personas_count": N, "pregenerated_personas": [...]})."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    personas = [str(p).strip() for p in (data.get("pregenerated_personas") or []) if str(p).strip()]
    if not personas:
        raise ValueError(f"No `pregenerated_personas` found in {json_path}")
    return personas


def load_questions(json_path):
    """Load the question pool (a flat JSON list of question strings)."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of question strings in {json_path}, "
                         f"got {type(data).__name__}")
    return [str(q).strip() for q in data if str(q).strip()]


def build_selections(personas, questions, k, seed):
    """For each persona, deterministically draw its k questions. The RNG is seeded
    once and consumed in persona order, so the whole selection is reproducible
    across runs -- this is what makes (persona_index, question_index) a stable cache
    key across resumes. Returns a list (len == len(personas)) of question lists."""
    rng = random.Random(seed)
    return [rng.sample(questions, k) for _ in personas]


def consolidate(personas, selections, cache_dir, output_path):
    """Assemble persona-qa-pairs.json from whatever is currently in the cache.
    Returns (total_pairs, missing). Written atomically so a crash mid-write cannot
    corrupt an existing good output."""
    output = []
    total_pairs = 0
    missing = 0
    for pidx, persona in enumerate(personas):
        pairs = []
        for qidx, question in enumerate(selections[pidx]):
            answer = _cached_answer(cache_dir, pidx, qidx, question)
            if answer is None:
                missing += 1
                continue
            pairs.append({"question": question, "answer": answer})
        total_pairs += len(pairs)
        output.append({"persona_index": pidx, "description": persona, "qa_pairs": pairs})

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
        description="Generate persona-conditioned Q&A pairs with the local Llama-3-8B (multi-GPU, cached/resumable).")
    ap.add_argument("--devices", type=int, nargs="+", default=DEFAULT_DEVICES,
                    help="GPU device IDs, e.g. --devices 1 2 3 4 5 6 7")
    ap.add_argument("--num_questions", type=int, default=NUM_QUESTIONS,
                    help=f"Questions sampled per persona (default: {NUM_QUESTIONS}).")
    ap.add_argument("--limit_personas", type=int, default=None,
                    help="Only process the first N personas (for validation).")
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--top_p", type=float, default=DEFAULT_TOP_P)
    ap.add_argument("--top_k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--seed", type=int, default=SEED,
                    help="Seed for the per-persona random question selection "
                         "(keep it constant across resumes so the cache keys line up).")
    ap.add_argument("--output", default=DST, help="Output JSON path.")
    ap.add_argument("--cache_dir", default=None,
                    help="Cache directory (default: <output without extension>.cache).")
    ap.add_argument("--fresh", action="store_true",
                    help="Clear the cache and regenerate everything from scratch.")
    args = ap.parse_args()

    personas = load_seed_pool("persona")
    questions = load_questions(QUESTION_JSON)
    if args.limit_personas is not None:
        personas = personas[: args.limit_personas]

    # Cap the per-persona sample at the pool size (sampling WITHOUT replacement so a
    # persona never gets the same question twice).
    k = min(args.num_questions, len(questions))
    if k < args.num_questions:
        print(f"WARNING: only {len(questions)} questions available; sampling {k} per "
              f"persona instead of {args.num_questions}.")

    cache_dir = args.cache_dir or (os.path.splitext(args.output)[0] + ".cache")
    if args.fresh and os.path.isdir(cache_dir):
        print(f"--fresh: clearing cache at {cache_dir}")
        shutil.rmtree(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    devices = [f"cuda:{d}" for d in args.devices]
    num_workers = len(devices)

    # Deterministic per-persona question selection (stable cache key across resumes).
    selections = build_selections(personas, questions, k, args.seed)

    # Build the pending task list, skipping anything already cached. The (pidx, qidx)
    # cache key is reproducible because `selections` is seed-deterministic.
    all_pending = []
    already_cached = 0
    for pidx, persona in enumerate(personas):
        for qidx, question in enumerate(selections[pidx]):
            if _cached_answer(cache_dir, pidx, qidx, question) is not None:
                already_cached += 1
                continue
            all_pending.append((pidx, persona, qidx, question))

    total_tasks = len(personas) * k

    print("=" * 60)
    print("Persona-conditioned Q&A generation - Multi-GPU (cached/resumable)")
    print("=" * 60)
    print(f"  Model            : {MODEL_NAME}")
    print(f"  Devices          : {devices}")
    print(f"  Personas         : {len(personas)}")
    print(f"  Questions/persona: {k}")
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
             SYSTEM_PROMPT, args.temperature, args.top_p, args.top_k, args.max_new_tokens, args.seed)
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
    total_pairs, missing = consolidate(personas, selections, cache_dir, args.output)

    print("\n" + "=" * 60)
    print("Q&A generation complete!")
    print(f"  Personas written : {len(personas)}")
    print(f"  Total Q&A pairs  : {total_pairs} / {total_tasks}")
    print(f"  Missing pairs    : {missing}")
    print(f"  Cache dir        : {cache_dir}")
    print(f"  Output written to: {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
