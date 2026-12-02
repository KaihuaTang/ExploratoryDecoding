#!/usr/bin/env python
"""Generate the three chatgpt_* TEST-split run pipelines (one per domain) from a single
template, so they stay consistent. Mirrors scripts/gemini_design/run_test_pipeline_20260708.sh:
sequential best-effort stages (baseline -> baseprompt -> promptplus -> explore_sampling_pselect),
idempotent (skip when evaluation.json exists), machine-readable STATUS + human LOG_TXT, pid lock.

Placeholders are @@...@@ (never collide with bash '{' '}') and filled with str.replace.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# per-domain: (embed_device, baseline_folder, baseprompt_folder, promptplus_folder,
#              pselect_source_flag, pselect_output_folder)
DOMAINS = {
    "poster": ("cuda:7", "baseline_chatgpt_t1p095k100", "baseprompt_chatgpt_t1p095k100",
               "promptplus_chatgpt_t1p095k100",
               "--style_source gemini", "explore_sampling_pselect_style_t1p095k100"),
    "persona": ("cuda:6", "baseline_persona_t1p095k100", "baseprompt_persona_t1p095k100",
                "promptplus_persona_t1p095k100",
                "--persona_source gemini", "explore_sampling_pselect_gemini_persona_t1p095k100"),
    "design": ("cuda:5", "baseline_chatgpt_t1p095k100", "baseprompt_chatgpt_t1p095k100",
               "promptplus_chatgpt_t1p095k100",
               "--style_source gemini", "explore_sampling_pselect_style_t1p095k100"),
}

TEMPLATE = r'''#!/usr/bin/env bash
# 20260708 chatgpt_@@DOM@@ TEST-split pipeline, run in the user-requested order:
#   baseline -> baseprompt -> promptplus -> explore_sampling_pselect
# Config: split=test, num_samples=10, temperature/top-k/top-p = DEFAULTS.
# Backbone: ChatGPT via models/chatgpt_engine.ChatGPTFallbackInference -- primary deployment
# gpt-5.4, automatic fallback to gpt-5.3-chat on a failed call. The Azure chat-completions
# backend takes no sampling params, so temperature/top_p/top_k are the model defaults (the
# t1p095k100 tag is inherited verbatim from the gemini pipeline's argparse defaults and does
# NOT affect ChatGPT decoding). Mirrors scripts/gemini_design/run_test_pipeline_20260708.sh.
#
# Design notes:
#   * Sequential, best-effort: a failed stage is logged and the driver CONTINUES so the
#     remaining independent stages still produce results.
#   * Idempotent: every stage is skipped when its evaluation.json already exists.
#   * STATUS file is machine-readable; the human record is appended live to LOG_TXT.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
source /mnt/cpfs/kaihua/anaconda3/etc/profile.d/conda.sh
conda activate vlm
export EMBED_DEVICE=@@EMBED@@
export PYTHONUNBUFFERED=1

HIST="$REPO/_history_chatgpt_@@DOM@@"
LOGDIR="$HIST/_logs"
TEST_DIR="$HIST/_test"
LOG_TXT="$HIST/20260708_chatgpt_@@DOM@@_test_logs.txt"
STATUS="$LOGDIR/pipeline_status.txt"
mkdir -p "$LOGDIR" "$TEST_DIR"

LOCK="$LOGDIR/pipeline.lock"
if [ -e "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
    echo "[driver] another pipeline (pid $(cat "$LOCK")) is running; exiting."
    exit 1
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

stamp() { date "+%F %T"; }
say()   { echo "[driver] $(stamp) $*"; }
rec()   { echo "$*" >> "$LOG_TXT"; }
setst() { echo "$1" > "$STATUS"; }

if [ ! -s "$LOG_TXT" ]; then
cat >> "$LOG_TXT" <<HDR
================================================================================
 chatgpt_@@DOM@@ experiment record  --  TEST split, num_samples=10
 started: $(stamp)
 backbone: gpt-5.4 (primary) -> gpt-5.3-chat (fallback)   via Azure chat-completions
 sampling: model defaults (temperature/top_p/top_k not sent; tag t1p095k100 is nominal)
 quality scoring: same ChatGPT engine   eval embed: @@EMBED@@
 order: baseline, baseprompt, promptplus, explore_sampling_pselect
 metrics key: distinct_10 (semantic diversity), utility_10 (quality*value),
              final/valid/compliance_ratio (%), avg_matrix_mean_similarity
================================================================================
HDR
fi

emit_eval() {  # $1 = path to evaluation.json ; $2 = label
    python - "$1" "$2" <<'PY' >> "$LOG_TXT" 2>/dev/null
import json, sys, os
p, label = sys.argv[1], sys.argv[2]
if not os.path.isfile(p):
    print(f"   metrics: (no evaluation.json at {p})"); sys.exit()
d = json.load(open(p))
order = ["distinct_10","utility_10","final_ratio","valid_ratio",
         "compliance_ratio","avg_matrix_mean_similarity"]
parts = [f"{k}={d[k]}" for k in order if k in d]
extra = [f"{k}={v}" for k,v in d.items() if k not in order and not isinstance(v,(list,dict))]
print("   metrics: " + "  ".join(parts + extra))
PY
}

# run_stage <num> <name> <logfile> <done_test_cmd> <eval_json_or_-> -- <command...>
run_stage() {
    local num="$1" name="$2" logf="$3" donecmd="$4" evaljson="$5"; shift 5
    [ "$1" = "--" ] && shift
    local t0 t1 dur rc
    rec ""
    rec "----- STAGE $num : $name --------------------------------------------------"
    rec "   command: $*"
    if eval "$donecmd" >/dev/null 2>&1; then
        say "STAGE $num $name: artifact exists, SKIP"
        setst "STAGE $num $name SKIP $(stamp)"
        rec "   status : SKIP (artifact already present)  at $(stamp)"
        [ "$evaljson" != "-" ] && emit_eval "$evaljson" "$name"
        return 0
    fi
    say "STAGE $num $name: START"
    setst "STAGE $num $name RUNNING $(stamp)"
    rec "   status : RUNNING since $(stamp)"
    t0=$(date +%s)
    "$@" >> "$logf" 2>&1
    rc=$?
    t1=$(date +%s); dur=$(( t1 - t0 ))
    if [ $rc -eq 0 ] && eval "$donecmd" >/dev/null 2>&1; then
        say "STAGE $num $name: DONE (rc=$rc, ${dur}s)"
        setst "STAGE $num $name DONE $(stamp)"
        rec "   status : DONE  rc=$rc  duration=${dur}s  finished $(stamp)"
        [ "$evaljson" != "-" ] && emit_eval "$evaljson" "$name"
    else
        say "STAGE $num $name: FAILED (rc=$rc, ${dur}s) -- see $logf ; continuing"
        setst "STAGE $num $name FAILED $(stamp)"
        rec "   status : FAILED  rc=$rc  duration=${dur}s  (see _logs/$(basename "$logf"))"
        rec "   tail   :"
        tail -n 15 "$logf" 2>/dev/null | sed 's/^/     | /' >> "$LOG_TXT"
    fi
    return 0
}

# ================= STAGE 1: baseline =================
run_stage 1 baseline "$LOGDIR/baseline.log" \
  "[ -f '$TEST_DIR/@@BASELINE_F@@/evaluation.json' ]" \
  "$TEST_DIR/@@BASELINE_F@@/evaluation.json" -- \
  python scripts/chatgpt_@@DOM@@/baseline.py --num_samples 10 --split test

# ================= STAGE 2: baseprompt =================
run_stage 2 baseprompt "$LOGDIR/baseprompt.log" \
  "[ -f '$TEST_DIR/@@BASEPROMPT_F@@/evaluation.json' ]" \
  "$TEST_DIR/@@BASEPROMPT_F@@/evaluation.json" -- \
  python scripts/chatgpt_@@DOM@@/baseprompt.py --num_samples 10 --split test

# ================= STAGE 3: promptplus =================
run_stage 3 promptplus "$LOGDIR/promptplus.log" \
  "[ -f '$TEST_DIR/@@PROMPTPLUS_F@@/evaluation.json' ]" \
  "$TEST_DIR/@@PROMPTPLUS_F@@/evaluation.json" -- \
  python scripts/chatgpt_@@DOM@@/promptplus.py --num_samples 10 --split test

# ================= STAGE 4: explore_sampling_pselect =================
run_stage 4 explore_sampling_pselect "$LOGDIR/pselect.log" \
  "[ -f '$TEST_DIR/@@PSELECT_F@@/evaluation.json' ]" \
  "$TEST_DIR/@@PSELECT_F@@/evaluation.json" -- \
  python scripts/chatgpt_@@DOM@@/explore_sampling_pselect.py --num_workers 12 \
    --num_samples 10 --num_each 10 --select_method farthest @@PSELECT_SRC@@ --split test \
    --output_folder @@PSELECT_F@@

setst "ALL_DONE $(stamp)"
say "ALL DONE"
rec ""; rec "================================================================================"
rec " pipeline finished: $(stamp)"
rec "================================================================================"
'''

for dom, (embed, base_f, bp_f, pp_f, psrc, pself) in DOMAINS.items():
    text = (TEMPLATE
            .replace("@@DOM@@", dom).replace("@@EMBED@@", embed)
            .replace("@@BASELINE_F@@", base_f).replace("@@BASEPROMPT_F@@", bp_f)
            .replace("@@PROMPTPLUS_F@@", pp_f).replace("@@PSELECT_SRC@@", psrc)
            .replace("@@PSELECT_F@@", pself))
    assert "@@" not in text, f"unfilled placeholder in {dom}"
    out = os.path.join(REPO, "scripts", f"chatgpt_{dom}", "run_test_pipeline_20260708.sh")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(out, 0o755)
    print("wrote", out)
