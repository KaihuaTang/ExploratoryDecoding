"""Appendix C, part 1: which novelty axis should Util_k score samples with?

Util_k = Σ_i p**i · novelty_i, gated by validity. Two design axes were open when
the metric was fixed: *how* a sample's novelty is scored, and *how* validity gates
the sum. This script re-runs the selection experiment behind that choice: for each
candidate (novelty axis × gating) it recomputes the per-task utility on a set of
run directories, and reports the Spearman correlation rho_T between that utility
and the per-task Dist_k, pooled over all (method, task) points. Dist_k is treated
as the anchor notion of diversity; the utility that tracks it best while adding
validity- and order-awareness wins.

Three of the five candidate axes ("maxcos", "selfbleu", "joint") were deleted from
util_eval.py on 2026-06-22 once "vendi" was adopted; they are restored here
verbatim from that commit's parent so this study stays reproducible. "vendi" and
"dpp" are imported from util_eval, so the reported numbers use the live metric
code for the two surviving axes.

Cosine Gram matrices come from each run's <run_dir>/_eval_cache, so a warm cache
makes this a CPU-only reproduction.

Usage:
    python utils/metric_design_axes.py <run_dir> [<run_dir> ...] [--json out.json]
"""
import json
import math
import os
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import util_eval as U

# The candidate axes, in the order they are reported.
AXES = ("vendi", "dpp", "maxcos", "selfbleu", "joint")
GATINGS = ("valuable", "hardcut")

AXIS_LABEL = {"vendi": "Vendi (ours)", "dpp": "DPP volume",
              "maxcos": "Max-cosine (prior work)", "joint": "Joint (geo. mean)",
              "selfbleu": "Self-BLEU"}

DEFAULT_SELFBLEU_NGRAM = 4


# ============ legacy novelty axes (restored from util_eval.py @ 035ee30^) ============

_BLEU_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[a-zA-Z0-9]+|\S")


def _bleu_tokens(text: str) -> list[str]:
    """Mixed CJK/Latin tokenizer for self-BLEU: every CJK character is its own
    token, each run of ASCII alphanumerics is one token, and any other non-space
    character (punctuation) is its own token."""
    return _BLEU_TOKEN_RE.findall(text.lower())


def _ngram_counts(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def emb_novelties(sim: np.ndarray) -> list[float]:
    """Per-sample embedding (semantic) novelty in decoding order:
    1 - max cosine similarity to every earlier sample. The first sample is
    all-novel (1.0); the diagonal self-pair is excluded."""
    n = int(sim.shape[0])
    out = [1.0] * n
    for i in range(1, n):
        out[i] = 1.0 - float(sim[i, :i].max())
    return out


def lex_novelties(contents: list[str], n_gram: int = DEFAULT_SELFBLEU_NGRAM,
                  epsilon: float = 0.1) -> list[float]:
    """Per-sample lexical (surface) novelty in decoding order:
    1 - self-BLEU of the sample against all earlier samples as references.

    self-BLEU is a smoothed sentence BLEU — uniform weights over orders
    1..n_gram and Chen & Cherry (2014) 'method1' epsilon smoothing for
    zero-count orders. The clip counts (max reference n-gram count) and the
    brevity-penalty reference length are accumulated incrementally over the
    earlier samples, so the whole pass is O(k * tokens) rather than O(k^2). The
    first sample is all-novel (1.0); an empty sample contributes 0.0 novelty and
    never becomes a reference."""
    toks = [_bleu_tokens(c or "") for c in contents]
    out = [1.0] * len(contents)
    w = 1.0 / n_gram
    max_ref = [Counter() for _ in range(n_gram + 1)]
    ref_lens: list[int] = []
    for i, cand in enumerate(toks):
        if not cand:
            if i > 0:
                out[i] = 0.0  # degenerate empty sample adds nothing
            continue
        if i > 0 and ref_lens:
            c = len(cand)
            log_p = 0.0
            for n in range(1, n_gram + 1):
                cand_counts = _ngram_counts(cand, n)
                total = max(sum(cand_counts.values()), 1)
                clipped = sum(min(cnt, max_ref[n][g]) for g, cnt in cand_counts.items())
                p_n = clipped / total if clipped else epsilon / total
                log_p += w * math.log(p_n)
            r = min(ref_lens, key=lambda rl: (abs(rl - c), rl))
            bp = 1.0 if c > r else math.exp(1.0 - r / c)
            out[i] = 1.0 - bp * math.exp(log_p)
        ref_lens.append(len(cand))
        for n in range(1, n_gram + 1):
            for g, cnt in _ngram_counts(cand, n).items():
                if cnt > max_ref[n][g]:
                    max_ref[n][g] = cnt
    return out


def axis_novelties(sim: np.ndarray, contents: list[str], axis: str) -> list[float]:
    """Per-sample novelty in decoding order under one candidate axis. "vendi" and
    "dpp" delegate to the live util_eval implementations."""
    if axis == "vendi":
        return U.vendi_novelties(sim)
    if axis == "dpp":
        return U.dpp_novelties(sim)
    emb = emb_novelties(sim)
    if axis == "maxcos":
        return emb
    lex = lex_novelties(contents)
    if axis == "selfbleu":
        return lex
    if axis == "joint":
        # geometric mean sqrt(e*l): a scale-preserving soft-AND, high only when
        # BOTH the semantic and the surface axis are novel.
        return [math.sqrt(max(e, 0.0) * max(l, 0.0)) for e, l in zip(emb, lex)]
    raise ValueError(f"unknown axis {axis!r}; choose from {AXES}")


# ==================== per-task quantities ====================


def task_utility_axis(sim, contents, samples, patience, axis, gating) -> float:
    """util_eval.task_utility generalised over the five candidate novelty axes.
    For axis="vendi" this is exactly util_eval.task_utility (asserted below)."""
    if gating == "valuable":
        valuable = U.final_1_indices(samples)
        if not valuable:
            return 0.0
        sub_sim = sim[np.ix_(valuable, valuable)]
        infos = axis_novelties(sub_sim, [contents[i] for i in valuable], axis)
        return sum((patience ** valuable[j]) * infos[j] for j in range(len(valuable)))
    if gating == "hardcut":
        infos = axis_novelties(sim, contents, axis)
        utility = 0.0
        for i in range(len(samples)):
            if samples[i].get("final_score") != 1:
                break
            utility += (patience ** i) * infos[i]
        return utility
    raise ValueError(f"unknown gating {gating!r}; choose from {GATINGS}")


def task_distinct(sim, samples, threshold=U.DEFAULT_CLUSTER_THRESHOLD) -> int:
    """Per-task Dist_k: the number of style clusters among the final-1 samples."""
    valuable = U.final_1_indices(samples)
    return len(U.cluster_by_similarity(sim[np.ix_(valuable, valuable)], threshold))


def _spearman(x, y) -> float:
    """Spearman rho with average ranks for ties (scipy-free)."""
    def rank(v):
        v = np.asarray(v, dtype=np.float64)
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=np.float64)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            r[order[i:j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx ** 2).sum()) * float((ry ** 2).sum()))
    return float((rx * ry).sum() / denom) if denom else float("nan")


def collect(run_dirs, patience=U.DEFAULT_USER_PATIENCE):
    """Per-task points pooled over every run dir: Dist_k plus the utility under
    every (axis, gating) pair. Also returns each run's mean vendi/hardcut utility
    as a self-check against its evaluation.json."""
    dist, utils = [], {(a, g): [] for a in AXES for g in GATINGS}
    per_run = {}
    for rd in run_dirs:
        task_files = U.list_task_files(rd)
        if not task_files:
            print(f"[axes] WARNING no task files in {rd}", file=sys.stderr)
            continue
        run_vendi = []
        for tp in task_files:
            samples = U.load_task(tp).get("samples", [])
            if not samples:
                continue
            sim, contents = U.task_similarity(tp)
            dist.append(task_distinct(sim, samples))
            for a in AXES:
                for g in GATINGS:
                    utils[(a, g)].append(
                        task_utility_axis(sim, contents, samples, patience, a, g))
            run_vendi.append(utils[("vendi", U.DEFAULT_QUALITY_MODE)][-1])
        per_run[rd] = round(float(np.mean(run_vendi)), 4) if run_vendi else None
        print(f"[axes] {len(task_files):4d} tasks  {os.path.basename(rd)}", file=sys.stderr)
    return dist, utils, per_run


def main(run_dirs, json_out=None):
    dist, utils, per_run = collect(run_dirs)
    print(f"\n{len(run_dirs)} runs, {len(dist)} task-level points\n")

    # Self-check: the live default (vendi + hardcut) must reproduce evaluation.json.
    bad = 0
    for rd, val in per_run.items():
        ev = os.path.join(rd, "evaluation.json")
        if val is None or not os.path.exists(ev):
            continue
        d = json.load(open(ev))
        key = next((k for k in d if k.startswith("utility_")), None)
        if key and abs(d[key] - val) > 1e-4:
            bad += 1
            print(f"  MISMATCH {os.path.basename(rd)}: recomputed {val} vs json {d[key]}")
    print(f"self-check: vendi/{U.DEFAULT_QUALITY_MODE} reproduces evaluation.json "
          f"for {len(per_run) - bad}/{len(per_run)} runs\n")

    rows = []
    print(f"{'Novelty / gating':<26}{'rho_T (valuable)':>18}{'rho_T (hard-cut)':>18}")
    for a in AXES:
        r = {g: _spearman(utils[(a, g)], dist) for g in GATINGS}
        rows.append(dict(axis=a, label=AXIS_LABEL[a],
                         valuable=round(r["valuable"], 4), hardcut=round(r["hardcut"], 4)))
        print(f"{AXIS_LABEL[a]:<26}{r['valuable']:>+18.4f}{r['hardcut']:>+18.4f}")

    if json_out:
        json.dump(dict(runs=run_dirs, n_points=len(dist), rows=rows,
                       per_run_vendi_hardcut=per_run),
                  open(json_out, "w"), indent=1)
        print(f"\nwrote {json_out}")
    return rows


if __name__ == "__main__":
    args = sys.argv[1:]
    json_out = None
    if "--json" in args:
        i = args.index("--json")
        json_out = args[i + 1]
        args = args[:i] + args[i + 2:]
    if not args:
        sys.exit(__doc__)
    main(args, json_out)
