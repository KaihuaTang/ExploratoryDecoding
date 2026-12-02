"""
explore_qwen_gen.py -- generate Qwen3-NATIVE soft-prompt answers (no scoring) to use as candidates
in explore_sampling_select_hybrid.py. Reuses soft prompts already sampled by a selfdesc run
(soft_prompts/sample_*.pt), so no Phase-A re-sampling. Multi-GPU.

For each test question x each of the first `num_samples` sampled soft prompts, Qwen3 generates one
answer (the soft prompt spliced into its training system prompt). Output task_*.json carry
samples[].content -- exactly what the hybrid/select scripts read as Qwen3 candidates.

Usage:
    conda activate vlm
    python scripts/gemini_persona/explore_qwen_gen.py --devices 1 2 3 4 5 6 \
        --num_samples 25 --split test --num_prompts 50 --output_folder qwen_gen_nq25_N50
"""
import os
import sys
import glob
import json
import random
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_QP = os.path.join(_REPO_ROOT, "scripts", "qwen3_persona")
for _p in (_REPO_ROOT, _QP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from explore_training import SYSTEM_PROMPT_TEMPLATE, MODEL_NAME as QWEN_MODEL, THINKING_MODE

PROMPT_JSON = os.path.join(_REPO_ROOT, "data", "raw", "persona-questions.json")
HISTORY_DIR = os.path.join(_REPO_ROOT, "_history_qwen3_persona", "_test")
SPLIT_SEED = 42
# Soft prompts already sampled by the selfdesc base run (100 of them).
DEFAULT_SOFT_DIR = os.path.join(_REPO_ROOT, "_history_gemini_persona", "_test",
                                "explore_sampling_selfdesc_persona_mixed_smote_t1p095k100", "soft_prompts")


def _append(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()


def _read_partials(d):
    done = {}
    for fp in sorted(glob.glob(os.path.join(d, "worker_*.jsonl"))):
        for line in open(fp, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    r = json.loads(line); done[(r["task_id"], r["sample_index"])] = r
                except json.JSONDecodeError:
                    pass
    return done


def worker(args):
    device, tasks, qwen_model, thinking, temp, top_p, top_k, max_new, partial_path = args
    if _QP not in sys.path:
        sys.path.insert(0, _QP)
    from models.qwen3_engine import Qwen3Inference
    print(f"[QGen {device}] loading Qwen3 for {len(tasks)} gens ...")
    engine = Qwen3Inference(model_name=qwen_model, device=device)
    n = 0
    for (tid, q, sidx, origin, sp_path) in tasks:
        ck = Qwen3Inference.load_soft_prompt(sp_path)
        soft = ck["soft_prompt"]
        tmpl = ck.get("system_prompt_template") or SYSTEM_PROMPT_TEMPLATE
        gen = engine.generate(prompt=q, system_prompt=tmpl, thinking_mode=thinking, do_sample=True,
                              temperature=temp, top_p=top_p, top_k=top_k, max_new_tokens=max_new,
                              soft_prompt_embeds=soft)
        _append(partial_path, {"task_id": tid, "sample_index": sidx, "prompt": q,
                               "generated_style": origin, "content": gen["content"]})
        n += 1
        if n % 25 == 0:
            print(f"[QGen {device}] {n}/{len(tasks)}")
    print(f"[QGen {device}] done ({n}).")
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--num_samples", type=int, default=25)
    p.add_argument("--split", type=str, choices=["all", "val", "test"], default="test")
    p.add_argument("--num_prompts", type=int, default=None)
    p.add_argument("--soft_dir", type=str, default=DEFAULT_SOFT_DIR)
    p.add_argument("--output_folder", type=str, required=True)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--top_k", type=int, default=100)
    p.add_argument("--max_new_tokens", type=int, default=2048)
    a = p.parse_args()

    out_dir = os.path.join(HISTORY_DIR, a.output_folder)
    os.makedirs(out_dir, exist_ok=True)
    partial_dir = os.path.join(out_dir, "_partial"); os.makedirs(partial_dir, exist_ok=True)

    qs = [str(x).strip() for x in json.load(open(PROMPT_JSON))]
    items = list(enumerate(qs))
    if a.split in ("val", "test"):
        random.Random(SPLIT_SEED).shuffle(items)
        nv = round(0.1 * len(items)); items = items[:nv] if a.split == "val" else items[nv:]
    if a.num_prompts is not None:
        items = items[:a.num_prompts]

    sp_files = sorted(glob.glob(os.path.join(a.soft_dir, "sample_*.pt")))[:a.num_samples]
    if len(sp_files) < a.num_samples:
        print(f"[Main] WARNING only {len(sp_files)} soft prompts available (<{a.num_samples}).")
    # origin label per soft prompt (from index.json if present)
    origins = {}
    idx_path = os.path.join(a.soft_dir, "index.json")
    if os.path.isfile(idx_path):
        for e in json.load(open(idx_path)).get("samples", []):
            origins[e["file"]] = e.get("origin", e["file"])

    all_tasks = []
    for tid, q in items:
        for sidx, sp in enumerate(sp_files, 1):
            all_tasks.append((tid, q, sidx, origins.get(os.path.basename(sp), os.path.basename(sp)), sp))
    done = _read_partials(partial_dir)
    pending = [t for t in all_tasks if (t[0], t[2]) not in done]
    print(f"[Main] {len(items)} questions x {len(sp_files)} soft prompts = {len(all_tasks)} answers; "
          f"{len(done)} cached, {len(pending)} pending.")

    devs = [f"cuda:{d}" for d in a.devices]; nw = len(devs)
    if pending:
        chunks = [[] for _ in range(nw)]
        for i, t in enumerate(pending):
            chunks[i % nw].append(t)
        wargs = [(devs[i], chunks[i], QWEN_MODEL, THINKING_MODE, a.temperature, a.top_p, a.top_k,
                  a.max_new_tokens, os.path.join(partial_dir, f"worker_{i}.jsonl")) for i in range(nw)]
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=nw, mp_context=ctx) as ex:
            futs = {ex.submit(worker, w): w[0] for w in wargs}
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception as e:
                    print(f"[Main] worker {futs[fut]} failed: {e}")
                    import traceback; traceback.print_exc()

    recs = _read_partials(partial_dir)
    bytask = {}
    for r in recs.values():
        bytask.setdefault(r["task_id"], []).append(r)
    for tid, q in items:
        s = sorted(bytask.get(tid, []), key=lambda x: x["sample_index"])
        json.dump({"config": {"qwen_model": QWEN_MODEL, "num_samples": len(s), "user_prompt": q},
                   "samples": s}, open(os.path.join(out_dir, "task_%03d.json" % tid), "w"),
                  ensure_ascii=False, indent=2)
    print(f"[Main] wrote {len(items)} task files -> {out_dir}")


if __name__ == "__main__":
    main()
