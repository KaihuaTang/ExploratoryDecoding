#!/usr/bin/env bash
# 20260713 chatgpt_design V2 TEST-split pipeline: rerun after the truncation fix.
#   baselinev2 -> basepromptv2 -> promptplusv2 -> pselectv2
# V2 FIX (the only change vs v1): generation max_new_tokens 2048 -> 8192. Diagnosis showed v1's
# ~48% final_ratio / utility<1 was NOT the prompt: gpt-5.4 needs ~4k completion tokens for a design
# proposal, the 2048 cap cut ~50% of them mid-sentence (finish_reason=length) and the valid judge
# correctly failed the truncated text (462/470 invalids had no sentence-final punctuation; the same
# prompts on gemini-3.5-flash scored 93-97% final). Prompts, scoring, split, num_samples and
# sampling params (model defaults; t/p/k not sent) are all UNCHANGED from v1.
# pselectv2 uses the v1-tuned winner config (num_each=10, style_pool_limit=100).
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
source /mnt/cpfs/kaihua/anaconda3/etc/profile.d/conda.sh
conda activate vlm
export EMBED_DEVICE=${EMBED_DEVICE:-cuda:5}
export PYTHONUNBUFFERED=1

HIST="$REPO/_history_chatgpt_design"
LOGDIR="$HIST/_logs"
TEST_DIR="$HIST/_test"
LOG_TXT="$HIST/20260708_chatgpt_design_test_logs.txt"
STATUS="$LOGDIR/pipeline_v2_status.txt"
mkdir -p "$LOGDIR" "$TEST_DIR"

LOCK="$LOGDIR/pipeline_v2.lock"
if [ -e "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
    echo "[driver] another v2 pipeline (pid $(cat "$LOCK")) is running; exiting."
    exit 1
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

stamp() { date "+%F %T"; }
say()   { echo "[driver] $(stamp) $*"; }
rec()   { echo "$*" >> "$LOG_TXT"; }
setst() { echo "$1" > "$STATUS"; }

# --- v2 section header in the organized record (append-once guard on the marker line) ---
if ! grep -q "V2 RERUN (truncation fix)" "$LOG_TXT" 2>/dev/null; then
cat >> "$LOG_TXT" <<HDR

================================================================================
 V2 RERUN (truncation fix)  --  chatgpt_design, TEST split, num_samples=10
 started: $(stamp)
 fix: generation max_new_tokens 2048 -> 8192 (v1: gpt-5.4 needed ~4k tokens per
      proposal; 2048 cut ~50% mid-sentence -> valid judge failed them -> final~48%,
      hardcut utility<1; same prompts on gemini scored 93-97% final).
 unchanged: prompts, scoring, split, sampling (model defaults), num_samples=10
 order: baselinev2, basepromptv2, promptplusv2, pselectv2 (ne10, style_pool=100)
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

# ================= STAGE 1: baselinev2 =================
run_stage 1 baselinev2 "$LOGDIR/baselinev2.log" \
  "[ -f '$TEST_DIR/baselinev2_chatgpt_t1p095k100/evaluation.json' ]" \
  "$TEST_DIR/baselinev2_chatgpt_t1p095k100/evaluation.json" -- \
  python scripts/chatgpt_design/baseline.py --num_samples 10 --split test \
    --output_folder baselinev2_chatgpt_t1p095k100

# ================= STAGE 2: basepromptv2 =================
run_stage 2 basepromptv2 "$LOGDIR/basepromptv2.log" \
  "[ -f '$TEST_DIR/basepromptv2_chatgpt_t1p095k100/evaluation.json' ]" \
  "$TEST_DIR/basepromptv2_chatgpt_t1p095k100/evaluation.json" -- \
  python scripts/chatgpt_design/baseprompt.py --num_samples 10 --split test \
    --output_folder basepromptv2_chatgpt_t1p095k100

# ================= STAGE 3: promptplusv2 =================
run_stage 3 promptplusv2 "$LOGDIR/promptplusv2.log" \
  "[ -f '$TEST_DIR/promptplusv2_chatgpt_t1p095k100/evaluation.json' ]" \
  "$TEST_DIR/promptplusv2_chatgpt_t1p095k100/evaluation.json" -- \
  python scripts/chatgpt_design/promptplus.py --num_samples 10 --split test \
    --output_folder promptplusv2_chatgpt_t1p095k100

# ================= STAGE 4: pselectv2 (v1-tuned config: ne10, pool=100) =================
run_stage 4 pselectv2 "$LOGDIR/pselectv2.log" \
  "[ -f '$TEST_DIR/explore_sampling_pselectv2_style_ne10p100_t1p095k100/evaluation.json' ]" \
  "$TEST_DIR/explore_sampling_pselectv2_style_ne10p100_t1p095k100/evaluation.json" -- \
  python scripts/chatgpt_design/explore_sampling_pselect.py --num_workers 12 \
    --num_samples 10 --num_each 10 --style_pool_limit 100 --select_method farthest \
    --style_source gemini --split test \
    --output_folder explore_sampling_pselectv2_style_ne10p100_t1p095k100

setst "ALL_DONE $(stamp)"
say "ALL DONE"
rec ""; rec "================================================================================"
rec " v2 pipeline finished: $(stamp)"
rec "================================================================================"
