"""External-judge robustness + language-matching re-check of finished runs
(paper Appendix A item 10 / limitations iv).

The pipelines score every sample with a judge from the SAME model family that
generated it (self-judging). This script re-judges finished run folders with an
EXTERNAL judge and reports how much the dashboard metrics move.

--mode validity (default), per run_dir:
  1. Every sample of every task_*.json is re-judged: validity with the external
     judge (--judge gpt -> Azure 'gpt-5.4' with 'gpt-5.3-chat' fallback;
     --judge gemini -> 'gemini-3.5-flash'), compliance ONLY when valid==1 --
     the pipelines' exact protocol (parse first 0/1 char, -1 on failure,
     final = valid*compliance) with the pipelines' exact judge templates.
     The persona/design/poster pipelines word those templates differently, so
     the task family is auto-detected from the run_dir path (--task overrides)
     and its verbatim template pair is used.
  2. A NEW run folder <out_root>/<basename(run_dir)>_rejudge_<judge>/ is
     written: every task_*.json copied with the three score fields REPLACED by
     the new judgments (originals preserved as valid_score_orig /
     compliance_score_orig / final_score_orig, statistics distributions
     refreshed), the original _eval_cache dir SYMLINKED (sample contents are
     unchanged -> fingerprints match -> no re-embedding), then
     util_eval.evaluate_all on the new folder -> evaluation.json.
  3. <new folder>/rejudge_summary.json: per-score-type agreement rate with the
     original judge (% same among samples where both judgments != -1) plus old
     vs new metrics (final_ratio / distinct_<k> / utility_<k> / ...).

--mode language: no metric recompute; ONE extra judge call per sample asking
  whether the response is written in the same language as the user prompt;
  writes <out_root>/<basename(run_dir)>_langcheck_<judge>.json with per-task
  and aggregate language-match ratios.

Resumable: task files whose output already exists in the destination are
skipped (validity: destination task_*.json exists; language: task already
present in the output json's per_task map).

Usage:
    python utils/rejudge_external.py --judge gpt --workers 8 \
        --out_root _history_ablation/rejudge \
        [--mode validity|language] <run_dir> [<run_dir> ...]
"""

import os
import sys
import json
import glob
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

# Ensure project root is importable (one level up from utils/)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from utils import util_eval

# ==================== Configuration ====================
# --judge gpt: ChatGPTFallbackInference primary deployment (its built-in
# fallback 'gpt-5.3-chat' catches primary failures, same as the chatgpt pipelines).
GPT_JUDGE_MODEL = "gpt-5.4"
# --judge gemini: same judge model the gemini pipelines score with.
GEMINI_JUDGE_MODEL = "gemini-3.5-flash"
DEFAULT_NUM_WORKERS = 8
DEFAULT_MODE = "validity"
# Final-evaluation embedding device. utils/util_eval.py loads Qwen3-Embedding-4B
# here; with the _eval_cache symlink in place the cache is warm and the model
# never actually loads, but keep it off the inference GPUs regardless.
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:7")
# The three per-sample score fields replaced by the re-judge (originals are
# preserved next to them with an "_orig" suffix).
SCORE_FIELDS = ("valid_score", "compliance_score", "final_score")

# Judge templates: copied VERBATIM per task family. The three pipelines use
# DIFFERENT (domain-worded) validity/compliance templates -- persona
# ("response"/"question", scripts/*persona*/baseline.py), design ("design
# proposal"/"design request", scripts/*design*/baseline.py) and poster ("ad
# copy"/"advertising request", scripts/*poster*/baseline.py); each family is
# internally consistent. The re-judge must use the SAME wording as the original
# judge so the external-judge delta is not confounded by a template change --
# the family is auto-detected from the run_dir path (--task overrides).
TASK_TEMPLATES = {
    "persona": {
        "valid": (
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
        ),
        "compliance": (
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
        ),
    },
    "design": {
        "valid": (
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
        ),
        "compliance": (
            "Judge whether the following design proposal is relevant to the design request the user "
            "made (i.e., whether it actually addresses the request rather than going off-topic).\n\n"
            "User request: {user_prompt}\n\n"
            "Model output: {content}\n\n"
            "Scoring criteria:\n"
            "- 0: Irrelevant. It is off-topic, misses the point, or gives no substantive design "
            "proposal for the request.\n"
            "- 1: Relevant. It does address the design request the user made.\n\n"
            "Output only a single digit (0 or 1), with nothing else.\n"
            "Final score: "
        ),
    },
    "poster": {
        "valid": (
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
        ),
        "compliance": (
            "Judge whether the following ad copy is relevant to the advertising request the user "
            "made (i.e., whether it actually addresses the request rather than going off-topic).\n\n"
            "User request: {user_prompt}\n\n"
            "Model output: {content}\n\n"
            "Scoring criteria:\n"
            "- 0: Irrelevant. It is off-topic, misses the point, or gives no substantive ad copy "
            "for the request.\n"
            "- 1: Relevant. It does address the advertising request the user made.\n\n"
            "Output only a single digit (0 or 1), with nothing else.\n"
            "Final score: "
        ),
    },
}


def detect_task_family(run_dir):
    """Task family of a run folder from its (absolute) path: exactly one of
    'persona'/'design'/'poster' must appear, else the caller must pass --task."""
    path = os.path.abspath(run_dir).lower()
    hits = [fam for fam in TASK_TEMPLATES if fam in path]
    if len(hits) == 1:
        return hits[0]
    raise ValueError(
        f"Cannot auto-detect the task family of {run_dir!r} "
        f"(path matches {hits or 'none'} of {sorted(TASK_TEMPLATES)}); "
        f"pass --task explicitly.")
# Language-matching check (--mode language), in the same house template style.
LANGUAGE_EVAL_TEMPLATE = (
    "Judge whether the following response is written in the same language as the user prompt.\n\n"
    "User prompt: {user_prompt}\n\n"
    "Response: {content}\n\n"
    "Scoring criteria:\n"
    "- 0: Different language. The response is mainly written in a different language from the "
    "user prompt (proper nouns, code snippets, or short quoted phrases do not count).\n"
    "- 1: Same language. The response is mainly written in the same language as the user prompt.\n\n"
    "Output only a single digit (0 or 1), with nothing else.\n"
    "Final score: "
)


# ==================== Judge engine ====================


def build_judge(judge):
    """External judge engine (lazy imports keep --help free of API deps)."""
    if judge == "gpt":
        from models.chatgpt_engine import ChatGPTFallbackInference
        return ChatGPTFallbackInference(model_name=GPT_JUDGE_MODEL)
    if judge == "gemini":
        from models.gemini_engine import GeminiInference
        return GeminiInference(model_name=GEMINI_JUDGE_MODEL)
    raise ValueError(f"Unknown --judge {judge!r} (expected 'gpt' or 'gemini')")


def _parse_binary(raw):
    for ch in raw:
        if ch in "01":
            return int(ch)
    return -1


def judge_validity(engine, templates, user_prompt, content):
    """Re-judge one sample; same protocol as the pipelines' process_task:
    valid first, compliance ONLY when valid==1, -1 on any failure,
    final = valid * compliance (or -1 when either judgment is -1).
    `templates` is the task family's {"valid": ..., "compliance": ...} pair."""
    valid_prompt = templates["valid"].format(content=content)
    valid_result = engine.generate(prompt=valid_prompt, thinking_budget=0)
    if valid_result.get("error"):
        valid_score = -1
    else:
        valid_score = _parse_binary(valid_result["content"].strip())

    if valid_score <= 0:
        compliance_score = -1
    else:
        compliance_prompt = templates["compliance"].format(user_prompt=user_prompt, content=content)
        compliance_result = engine.generate(prompt=compliance_prompt, thinking_budget=0)
        if compliance_result.get("error"):
            compliance_score = -1
        else:
            compliance_score = _parse_binary(compliance_result["content"].strip())

    if valid_score < 0 or compliance_score < 0:
        final_score = -1
    else:
        final_score = valid_score * compliance_score
    return valid_score, compliance_score, final_score


def judge_language(engine, user_prompt, content):
    """One judge call: is the response in the same language as the user prompt?"""
    prompt = LANGUAGE_EVAL_TEMPLATE.format(user_prompt=user_prompt, content=content)
    result = engine.generate(prompt=prompt, thinking_budget=0)
    if result.get("error"):
        return -1
    return _parse_binary(result["content"].strip())


# ==================== Shared helpers ====================


def _list_task_files(run_dir):
    return sorted(glob.glob(os.path.join(run_dir, "task_*.json")))


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _dump_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _sample_user_prompt(task, sample):
    """The string the pipelines pass as {user_prompt} to the compliance judge:
    the raw user request. In every pipeline this is stored per-sample as
    sample["prompt"] (persona: == full question; design/poster: the raw request,
    NOT the style-instruction gen prompt); fall back to config.user_prompt."""
    return sample.get("prompt") or task.get("config", {}).get("user_prompt", "")


def run_final_evaluation(output_dir, embed_device=EMBED_DEVICE):
    """Compute the dashboard metrics with utils/util_eval.evaluate_all
    (same as the pipelines' run_final_evaluation)."""
    util_eval.EMBED_DEVICE = embed_device

    print("\n" + "=" * 60)
    print("Final Evaluation (utils/util_eval.py)")
    print("=" * 60)
    metrics = util_eval.evaluate_all(output_dir)
    for name, value in metrics.items():
        print(f"  {name}: {value}")

    eval_path = os.path.join(output_dir, "evaluation.json")
    _dump_json(metrics, eval_path)
    print(f"  Metrics saved to: {eval_path}")
    print("=" * 60)
    return metrics


# ==================== Mode: validity (re-judge) ====================


def _refresh_statistics(task):
    """Recompute the score distributions in the statistics block so the copied
    task json stays self-consistent with the replaced per-sample scores."""
    stats = task.get("statistics")
    if not isinstance(stats, dict):
        return
    samples = task.get("samples", [])
    for name, key in (("valid_distribution", "valid_score"),
                      ("compliance_distribution", "compliance_score"),
                      ("final_distribution", "final_score")):
        scores = [s.get(key) for s in samples]
        stats[name] = {"0": scores.count(0), "1": scores.count(1), "invalid": scores.count(-1)}


def _symlink_eval_cache(run_dir, dest_dir):
    """Symlink the original _eval_cache into the new folder. Sample contents are
    unchanged, so the cached fingerprints match and evaluate_all never re-embeds
    (and never writes through the symlink)."""
    src_cache = os.path.join(run_dir, util_eval.EVAL_CACHE_DIRNAME)
    dst_cache = os.path.join(dest_dir, util_eval.EVAL_CACHE_DIRNAME)
    if os.path.isdir(src_cache) and not os.path.lexists(dst_cache):
        os.symlink(os.path.abspath(src_cache), dst_cache)
        print(f"  Symlinked eval cache: {dst_cache} -> {src_cache}")


def _score_agreement(dest_dir):
    """Per-score-type agreement between the original and the external judge:
    % identical among samples where both judgments != -1."""
    counters = {key: {"n_compared": 0, "n_same": 0} for key in SCORE_FIELDS}
    n_samples, task_files = 0, _list_task_files(dest_dir)
    for tf in task_files:
        for s in _load_json(tf).get("samples", []):
            n_samples += 1
            for key in SCORE_FIELDS:
                new, old = s.get(key), s.get(key + "_orig")
                if new is None or old is None or new == -1 or old == -1:
                    continue
                counters[key]["n_compared"] += 1
                counters[key]["n_same"] += int(new == old)
    for c in counters.values():
        c["agreement_pct"] = (round(100.0 * c["n_same"] / c["n_compared"], 1)
                              if c["n_compared"] else None)
    return counters, len(task_files), n_samples


def rejudge_run(engine, judge, run_dir, out_root, num_workers, skip_eval, task_family):
    """Re-judge one run folder with the external judge and write the rejudged
    copy + evaluation.json + rejudge_summary.json under out_root. `task_family`
    picks the pipeline's own verbatim judge templates ('auto' = from the path)."""
    run_dir = os.path.abspath(run_dir)
    family = detect_task_family(run_dir) if task_family == "auto" else task_family
    templates = TASK_TEMPLATES[family]
    base = os.path.basename(os.path.normpath(run_dir))
    dest_dir = os.path.join(out_root, f"{base}_rejudge_{judge}")
    os.makedirs(dest_dir, exist_ok=True)

    task_files = _list_task_files(run_dir)
    if not task_files:
        print(f"[rejudge] No task_*.json in {run_dir}, skipping.")
        return

    # Resume: skip task files whose rejudged copy already exists.
    pending = [tf for tf in task_files
               if not os.path.exists(os.path.join(dest_dir, os.path.basename(tf)))]

    print("=" * 60)
    print(f"Re-judge (external judge: {judge} / {engine.model_name})")
    print(f"  Task family: {family} (templates copied verbatim from scripts/*{family}*/baseline.py)")
    print(f"  Source run: {run_dir}")
    print(f"  Output run: {dest_dir}")
    print(f"  Tasks: {len(task_files)} total, {len(pending)} pending "
          f"({len(task_files) - len(pending)} already done)")
    print("=" * 60)

    # Load pending tasks, tag provenance, and count per-file remaining samples.
    tasks, remaining = {}, {}
    for tf in pending:
        task = _load_json(tf)
        task.setdefault("config", {})["rejudge"] = {
            "judge": judge, "judge_model": engine.model_name,
            "task_family": family, "source_run": run_dir}
        tasks[tf] = task
        remaining[tf] = len(task.get("samples", []))

    def _finish_file(tf):
        _refresh_statistics(tasks[tf])
        out_file = os.path.join(dest_dir, os.path.basename(tf))
        _dump_json(tasks[tf], out_file)
        print(f"  [rejudge] Wrote {out_file}")

    # Sample-less files need no judging.
    for tf in [tf for tf, n in remaining.items() if n == 0]:
        _finish_file(tf)
        del remaining[tf]

    # One thread-pool job per sample; results are applied (and files written as
    # they complete) in the main thread, so no locking is needed.
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {}
        for tf in remaining:
            for sample in tasks[tf].get("samples", []):
                fut = executor.submit(
                    judge_validity, engine, templates,
                    _sample_user_prompt(tasks[tf], sample), sample.get("content", ""))
                futures[fut] = (tf, sample)
        for future in as_completed(futures):
            tf, sample = futures[future]
            try:
                valid_score, compliance_score, final_score = future.result()
            except Exception as e:
                print(f"  [rejudge] Sample judging raised: {e}")
                valid_score = compliance_score = final_score = -1
            for key in SCORE_FIELDS:
                sample[key + "_orig"] = sample.get(key)
            sample["valid_score"] = valid_score
            sample["compliance_score"] = compliance_score
            sample["final_score"] = final_score
            print(f"  [Task {sample.get('task_id')}, Sample {sample.get('sample_index')}] "
                  f"Valid: {valid_score}, Compliance: {compliance_score}, "
                  f"Final: {final_score} (orig final: {sample['final_score_orig']})")
            remaining[tf] -= 1
            if remaining[tf] == 0:
                _finish_file(tf)

    # Eval cache symlink + metrics on the rejudged folder.
    _symlink_eval_cache(run_dir, dest_dir)
    metrics_new = None
    if not skip_eval:
        metrics_new = run_final_evaluation(dest_dir, embed_device=EMBED_DEVICE)
    elif os.path.exists(os.path.join(dest_dir, "evaluation.json")):
        # --skip_eval on a resumed run: reuse the metrics of the earlier pass.
        metrics_new = _load_json(os.path.join(dest_dir, "evaluation.json"))

    # Old metrics: read the original evaluation.json when available; only
    # recompute (warm cache -> cheap) when it is missing and eval is enabled.
    orig_eval_path = os.path.join(run_dir, "evaluation.json")
    if os.path.exists(orig_eval_path):
        metrics_orig = _load_json(orig_eval_path)
    elif not skip_eval:
        print(f"[rejudge] {orig_eval_path} missing; computing original metrics.")
        metrics_orig = util_eval.evaluate_all(run_dir)
    else:
        metrics_orig = None

    agreement, n_tasks, n_samples = _score_agreement(dest_dir)
    metrics_delta = None
    if metrics_orig and metrics_new:
        metrics_delta = {
            k: round(metrics_new[k] - metrics_orig[k], 4)
            for k in metrics_new
            if k in metrics_orig and isinstance(metrics_new[k], (int, float))
            and isinstance(metrics_orig[k], (int, float))}

    summary = {
        "mode": "validity",
        "judge": judge,
        "judge_model": engine.model_name,
        "task_family": family,
        "source_run": run_dir,
        "rejudged_run": dest_dir,
        "num_tasks": n_tasks,
        "num_samples": n_samples,
        "agreement": agreement,
        "metrics_orig": metrics_orig,
        "metrics_rejudged": metrics_new,
        "metrics_delta": metrics_delta,
    }
    summary_path = os.path.join(dest_dir, "rejudge_summary.json")
    _dump_json(summary, summary_path)

    print("\n" + "=" * 60)
    print(f"Re-judge summary ({base}, judge={judge})")
    for key, c in agreement.items():
        print(f"  {key}: agreement {c['agreement_pct']}% "
              f"({c['n_same']}/{c['n_compared']} compared)")
    if metrics_delta:
        for k, d in metrics_delta.items():
            print(f"  {k}: {metrics_orig[k]} -> {metrics_new[k]} (delta {d:+g})")
    print(f"  Summary saved to: {summary_path}")
    print("=" * 60)


# ==================== Mode: language (same-language check) ====================


def _language_aggregate(per_task):
    n_samples = sum(t["num_samples"] for t in per_task.values())
    n_match = sum(t["match"] for t in per_task.values())
    n_mismatch = sum(t["mismatch"] for t in per_task.values())
    n_judged = n_match + n_mismatch
    ratios = [t["match_ratio"] for t in per_task.values() if t["match_ratio"] is not None]
    return {
        "num_tasks": len(per_task),
        "num_samples": n_samples,
        "num_judged": n_judged,
        "num_match": n_match,
        "num_mismatch": n_mismatch,
        "num_unjudged": n_samples - n_judged,
        "micro_match_ratio": round(n_match / n_judged, 4) if n_judged else None,
        "macro_match_ratio": round(sum(ratios) / len(ratios), 4) if ratios else None,
    }


def langcheck_run(engine, judge, run_dir, out_root, num_workers):
    """Language-matching check of one run folder: one judge call per sample,
    per-task + aggregate match ratios into a single json (no metric recompute)."""
    run_dir = os.path.abspath(run_dir)
    base = os.path.basename(os.path.normpath(run_dir))
    out_path = os.path.join(out_root, f"{base}_langcheck_{judge}.json")

    # Resume: tasks already present in an existing output json are skipped.
    per_task = {}
    if os.path.exists(out_path):
        try:
            per_task = _load_json(out_path).get("per_task", {})
        except Exception as e:
            print(f"[langcheck] Could not resume from {out_path}: {e}")
    task_files = _list_task_files(run_dir)
    if not task_files:
        print(f"[langcheck] No task_*.json in {run_dir}, skipping.")
        return
    pending = [tf for tf in task_files
               if os.path.splitext(os.path.basename(tf))[0] not in per_task]

    print("=" * 60)
    print(f"Language check (external judge: {judge} / {engine.model_name})")
    print(f"  Source run: {run_dir}")
    print(f"  Output: {out_path}")
    print(f"  Tasks: {len(task_files)} total, {len(pending)} pending "
          f"({len(task_files) - len(pending)} already done)")
    print("=" * 60)

    def _write_output():
        _dump_json({
            "mode": "language",
            "judge": judge,
            "judge_model": engine.model_name,
            "source_run": run_dir,
            "aggregate": _language_aggregate(per_task),
            "per_task": dict(sorted(per_task.items())),
        }, out_path)

    def _finish_task(stem, task, scores):
        n_match, n_mismatch = scores.count(1), scores.count(0)
        n_judged = n_match + n_mismatch
        samples = task.get("samples", [])
        per_task[stem] = {
            "task_id": samples[0].get("task_id") if samples else None,
            "num_samples": len(scores),
            "match": n_match,
            "mismatch": n_mismatch,
            "unjudged": scores.count(-1),
            "match_ratio": round(n_match / n_judged, 4) if n_judged else None,
            "scores": scores,
        }
        _write_output()  # rewrite after every finished task -> crash-resumable
        print(f"  [langcheck] {stem}: {n_match}/{n_judged} same-language "
              f"({per_task[stem]['match_ratio']})")

    tasks, scores, remaining = {}, {}, {}
    for tf in pending:
        stem = os.path.splitext(os.path.basename(tf))[0]
        task = _load_json(tf)
        tasks[stem] = task
        n = len(task.get("samples", []))
        scores[stem] = [-1] * n
        remaining[stem] = n
        if n == 0:
            _finish_task(stem, task, scores[stem])

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {}
        for stem, task in tasks.items():
            for pos, sample in enumerate(task.get("samples", [])):
                user_prompt = task.get("config", {}).get("user_prompt") or sample.get("prompt", "")
                fut = executor.submit(judge_language, engine, user_prompt,
                                      sample.get("content", ""))
                futures[fut] = (stem, pos)
        for future in as_completed(futures):
            stem, pos = futures[future]
            try:
                scores[stem][pos] = future.result()
            except Exception as e:
                print(f"  [langcheck] Sample judging raised: {e}")
                scores[stem][pos] = -1
            remaining[stem] -= 1
            if remaining[stem] == 0:
                _finish_task(stem, tasks[stem], scores[stem])

    _write_output()
    agg = _language_aggregate(per_task)
    print("\n" + "=" * 60)
    print(f"Language-check summary ({base}, judge={judge})")
    print(f"  Samples judged: {agg['num_judged']}/{agg['num_samples']}")
    print(f"  Micro match ratio: {agg['micro_match_ratio']}")
    print(f"  Macro match ratio: {agg['macro_match_ratio']}")
    print(f"  Saved to: {out_path}")
    print("=" * 60)


# ==================== Main Logic ====================


def parse_args():
    parser = argparse.ArgumentParser(
        description="External-judge robustness (re-judge validity/compliance) and "
                    "language-matching check over finished run folders.")
    parser.add_argument("run_dirs", nargs="+",
                        help="Run folder(s) containing task_*.json files")
    parser.add_argument("--judge", type=str, choices=["gpt", "gemini"], default="gpt",
                        help=f"External judge: gpt -> {GPT_JUDGE_MODEL} (Azure, with fallback), "
                             f"gemini -> {GEMINI_JUDGE_MODEL} (default: %(default)s)")
    parser.add_argument("--workers", type=int, default=DEFAULT_NUM_WORKERS,
                        help="Number of concurrent API workers (threads) "
                             f"(default: {DEFAULT_NUM_WORKERS})")
    parser.add_argument("--out_root", type=str, required=True,
                        help="Directory the rejudged run folders / langcheck jsons are written under")
    parser.add_argument("--mode", type=str, choices=["validity", "language"], default=DEFAULT_MODE,
                        help="validity: re-judge scores + recompute metrics; "
                             "language: same-language check only (default: %(default)s)")
    parser.add_argument("--skip_eval", action="store_true",
                        help="Skip the final evaluation pass (validity mode only).")
    parser.add_argument("--task", type=str, choices=["auto", "persona", "design", "poster"],
                        default="auto",
                        help="Task family whose verbatim judge templates to use (the three "
                             "pipelines word validity/compliance differently). 'auto' detects "
                             "it from each run_dir path (default: %(default)s).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out_root = os.path.abspath(args.out_root)
    os.makedirs(out_root, exist_ok=True)
    engine = build_judge(args.judge)
    for run_dir in args.run_dirs:
        if args.mode == "validity":
            rejudge_run(engine, args.judge, run_dir, out_root, args.workers,
                        args.skip_eval, args.task)
        else:
            langcheck_run(engine, args.judge, run_dir, out_root, args.workers)
