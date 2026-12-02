#!/usr/bin/env bash
# 20260714 chatgpt_design pselect V2 tuning -- VAL sweep under the FIXED scoring (gen 8192 tokens).
# Context: v2 test run (truncation fixed) gives promptplusv2 1.260/1.5657 and pselectv2(ne10,p100)
# 1.290/1.5631 -- pselect wins distinct, trails utility by 0.0026 (~0.2%). Per the standing rule
# (beat promptplus on BOTH, sampling params fixed) we sweep the honest levers num_each /
# style_pool_limit around the anchor, on split=val (val_repeat=3, seed 42). The v1 val sweep is
# INVALID under v2 scoring (its utilities were truncation artifacts), so this re-sweeps cleanly,
# including the anchor itself for same-split calibration.
# Selection rule: among configs with val distinct >= anchor's val distinct - 0.05, max val utility;
# winner (if != anchor) is confirmed on split=test and compared to promptplusv2.
# Idempotent: a config whose evaluation.json exists is skipped.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
source /mnt/cpfs/kaihua/anaconda3/etc/profile.d/conda.sh
conda activate vlm
export EMBED_DEVICE=${EMBED_DEVICE:-cuda:7}
export PYTHONUNBUFFERED=1

HIST="$REPO/_history_chatgpt_design"
LOGDIR="$HIST/_logs"
TEST_DIR="$HIST/_test"
LOG_TXT="$HIST/20260714_pselectv2_tuning_logs.txt"
STATUS="$LOGDIR/pselectv2_sweep_status.txt"
mkdir -p "$LOGDIR" "$TEST_DIR"

stamp() { date "+%F %T"; }
say()   { echo "[sweep] $(stamp) $*"; }
rec()   { echo "$*" >> "$LOG_TXT"; }
setst() { echo "$1" > "$STATUS"; }

if [ ! -s "$LOG_TXT" ]; then
cat >> "$LOG_TXT" <<HDR
================================================================================
 chatgpt_design pselect V2 TUNING -- VAL sweep under fixed scoring (gen 8192)
 started: $(stamp)
 backbone: gpt-5.4 -> gpt-5.3-chat   fixed: sampling=model defaults, farthest, shuffled, gemini pool
 protocol: split=val, val_repeat=3, seed=42, num_samples=10
 levers  : num_each (cand=2*ne), style_pool_limit   anchor: ne10_p100 (test 1.290/1.5631)
 target  : beat promptplusv2-test  distinct_10=1.260  utility_10=1.5657  on BOTH axes
================================================================================
HDR
fi

emit_eval() {  # $1 = evaluation.json ; $2 = label
    python - "$1" "$2" <<'PY' >> "$LOG_TXT" 2>/dev/null
import json, sys, os
p, label = sys.argv[1], sys.argv[2]
if not os.path.isfile(p):
    print(f"   metrics: (no evaluation.json at {p})"); sys.exit()
d = json.load(open(p))
order = ["distinct_10","utility_10","final_ratio","valid_ratio",
         "compliance_ratio","avg_matrix_mean_similarity"]
parts = [f"{k}={d[k]}" for k in order if k in d]
print("   metrics: " + "  ".join(parts))
PY
}

# label : num_each : style_pool_limit   (all farthest; cand = 2*num_each)
CONFIGS=(
  "ne10_p100:10:100"
  "ne8_p100:8:100"
  "ne15_p100:15:100"
  "ne25_p100:25:100"
  "ne10_p50:10:50"
)

for cfg in "${CONFIGS[@]}"; do
  IFS=':' read -r label ne pool <<<"$cfg"
  out="pselect_val_v2_${label}"
  evaljson="$TEST_DIR/$out/evaluation.json"
  logf="$LOGDIR/pselect_val_v2_${label}.log"
  rec ""
  rec "----- CONFIG $label  (num_each=$ne  pool=$pool  cand=$((2*ne))) --------"
  if [ -f "$evaljson" ]; then
    say "$label: artifact exists, SKIP"; setst "$label SKIP $(stamp)"
    rec "   status : SKIP (evaluation.json present)  at $(stamp)"; emit_eval "$evaljson" "$label"; continue
  fi
  say "$label: START (num_each=$ne pool=$pool)"; setst "$label RUNNING $(stamp)"
  rec "   status : RUNNING since $(stamp)"
  t0=$(date +%s)
  python scripts/chatgpt_design/explore_sampling_pselect.py \
    --num_workers 12 --num_samples 10 --num_each "$ne" --style_pool_limit "$pool" \
    --select_method farthest --style_source gemini --split val --val_repeat 3 --seed 42 \
    --output_folder "$out" >> "$logf" 2>&1
  rc=$?
  t1=$(date +%s); dur=$(( t1 - t0 ))
  if [ $rc -eq 0 ] && [ -f "$evaljson" ]; then
    say "$label: DONE (rc=$rc, ${dur}s)"; setst "$label DONE $(stamp)"
    rec "   status : DONE  rc=$rc  duration=${dur}s  finished $(stamp)"; emit_eval "$evaljson" "$label"
  else
    say "$label: FAILED (rc=$rc, ${dur}s) -- see $logf ; continuing"; setst "$label FAILED $(stamp)"
    rec "   status : FAILED  rc=$rc  duration=${dur}s  (see _logs/$(basename "$logf"))"
    tail -n 15 "$logf" 2>/dev/null | sed 's/^/     | /' >> "$LOG_TXT"
  fi
done

rec ""; rec "================================================================================"
rec " V2 VAL SWEEP SUMMARY (split=val, val_repeat=3, seed 42, num_samples=10)"
rec "--------------------------------------------------------------------------------"
python - "$TEST_DIR" >> "$LOG_TXT" <<'PY'
import json, os, sys
tdir = sys.argv[1]
rows = [("ne10_p100",20,100),("ne8_p100",16,100),("ne15_p100",30,100),
        ("ne25_p100",50,100),("ne10_p50",20,50)]
print(f" {'config':<11}{'cand':>5}{'pool':>6}  {'distinct10':>10}{'utility10':>10}{'final%':>8}{'simMean':>9}")
data={}
for label, cand, pool in rows:
    p = os.path.join(tdir, f"pselect_val_v2_{label}", "evaluation.json")
    if not os.path.isfile(p):
        print(f" {label:<11}{cand:>5}{pool:>6}  (missing)"); continue
    d = json.load(open(p)); data[label]=d
    print(f" {label:<11}{cand:>5}{pool:>6}  {d.get('distinct_10',0):>10.3f}{d.get('utility_10',0):>10.4f}"
          f"{d.get('final_ratio',0):>8.1f}{d.get('avg_matrix_mean_similarity',0):>9.4f}")
a = data.get("ne10_p100")
if a:
    print(f"\n anchor ne10_p100 val: distinct={a['distinct_10']:.3f} utility={a['utility_10']:.4f}")
    cands = [(l,d) for l,d in data.items() if l!="ne10_p100"
             and d['distinct_10'] >= a['distinct_10']-0.05 and d['utility_10'] > a['utility_10']]
    if cands:
        best = max(cands, key=lambda x: x[1]['utility_10'])
        print(f" candidate to confirm on TEST: {best[0]} "
              f"(val {best[1]['distinct_10']:.3f}/{best[1]['utility_10']:.4f})")
    else:
        print(" no config beats the anchor's val utility without losing distinct;")
        print(" anchor ne10_p100 stands (test: distinct WIN +0.03, utility -0.0026 ~ noise).")
PY
rec "================================================================================"

setst "ALL_DONE $(stamp)"
say "V2 VAL SWEEP ALL DONE"
