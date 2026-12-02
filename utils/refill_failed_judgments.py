#!/usr/bin/env python
"""Re-judge ONLY the API-failure samples (-1 scores) of completed runs, in place.

Motivation (2026-07-10 campaign): transient judge-API failures (PoolTimeout /
503 storms) leave samples with valid_score == -1, or valid_score == 1 with
compliance_score == -1. Those -1s are NOT judgments; they depress final_ratio
and zero whole tasks under hardcut utility. This tool refills exactly those
samples with the pipeline's OWN judge (qwen3-generated runs -> gemini-3.1-
flash-lite; gemini-generated runs -> gemini-3.5-flash, detected from the task
config "model" field), rewrites the task_*.json in place (statistics refreshed),
then re-runs evaluate_all so evaluation.json reflects the repaired scores.

Judged-invalid samples (valid_score == 0, compliance -1 by protocol) are
untouched -- those are real judgments.

Usage:
    python utils/refill_failed_judgments.py <run_dir> [<run_dir> ...] [--workers 8]
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from utils.rejudge_external import TASK_TEMPLATES, detect_task_family  # noqa: E402

EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:7")


def parse_binary(text):
    for ch in (text or ""):
        if ch in "01":
            return int(ch)
    return -1


def refill_run(run_dir, workers, task=None):
    from models.gemini_engine import GeminiInference

    family = task or detect_task_family(run_dir)
    templates = TASK_TEMPLATES[family]
    valid_tmpl, comp_tmpl = templates["valid"], templates["compliance"]

    task_files = sorted(glob.glob(os.path.join(run_dir, "task_*.json")))
    if not task_files:
        print(f"[refill] {run_dir}: no task files, skipping")
        return

    # judge model = the pipeline's own judge
    model = json.load(open(task_files[0])).get("config", {}).get("model", "")
    judge_name = "gemini-3.5-flash" if "gemini" in model else "gemini-3.1-flash-lite"
    engine = GeminiInference(model_name=judge_name, retry_interval=10)

    # collect (file, sample_idx, need_valid) jobs
    jobs = []
    docs = {}
    for tf in task_files:
        d = json.load(open(tf))
        docs[tf] = d
        for i, s in enumerate(d.get("samples", [])):
            v, c = s.get("valid_score", -1), s.get("compliance_score", -1)
            if v == -1 or (v == 1 and c == -1):
                jobs.append((tf, i, v == -1))
    if not jobs:
        print(f"[refill] {run_dir}: nothing to refill")
        return
    print(f"[refill] {run_dir}: {len(jobs)} samples to re-judge with {judge_name} ({family})")

    def judge(job):
        tf, i, need_valid = job
        s = docs[tf]["samples"][i]
        content = s.get("content", "")
        user_prompt = s.get("prompt") or docs[tf]["config"].get("user_prompt", "")
        v = s.get("valid_score", -1)
        if need_valid:
            r = engine.generate(prompt=valid_tmpl.format(content=content), thinking_budget=0)
            v = parse_binary(r.get("content"))
        c = -1
        if v == 1:
            r = engine.generate(prompt=comp_tmpl.format(user_prompt=user_prompt, content=content),
                                thinking_budget=0)
            c = parse_binary(r.get("content"))
        elif v == 0:
            c = -1
        return tf, i, v, c

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(judge, j) for j in jobs]):
            tf, i, v, c = fut.result()
            s = docs[tf]["samples"][i]
            s["valid_score"], s["compliance_score"] = v, c
            # pipelines' convention (verified on run data): v=1 & judged c -> v*c;
            # v=0 -> compliance skipped -> final -1; any remaining API failure -> -1
            if v == 1 and c in (0, 1):
                s["final_score"] = v * c
            else:
                s["final_score"] = -1
            done += 1
            if done % 50 == 0:
                print(f"[refill]   {done}/{len(jobs)}")

    # rewrite files + refresh distributions
    for tf, d in docs.items():
        samples = d.get("samples", [])
        for key, field in (("valid_distribution", "valid_score"),
                           ("compliance_distribution", "compliance_score"),
                           ("final_distribution", "final_score")):
            vals = [s.get(field, -1) for s in samples]
            if "statistics" in d:
                d["statistics"][key] = {"0": vals.count(0), "1": vals.count(1),
                                        "invalid": vals.count(-1)}
        with open(tf, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)

    # re-evaluate (warm _eval_cache -> CPU-only)
    from utils import util_eval
    util_eval.EMBED_DEVICE = EMBED_DEVICE
    metrics = util_eval.evaluate_all(run_dir)
    with open(os.path.join(run_dir, "evaluation.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[refill] {run_dir}: DONE -> {metrics}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--task", choices=["persona", "design", "poster"], default=None,
                    help="task family override when the run path does not contain it")
    args = ap.parse_args()
    for rd in args.run_dirs:
        if not os.path.isfile(os.path.join(rd, "evaluation.json")):
            print(f"[refill] {rd}: not a completed run (no evaluation.json), skipping")
            continue
        refill_run(rd.rstrip("/"), args.workers, task=args.task)


if __name__ == "__main__":
    main()
