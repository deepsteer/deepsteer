#!/usr/bin/env bash
# C2-JAB cycle 1's pod A3: student 2 trained, its gate, student 1's served check, the 216 loops and the read
# (GPC_PLAN.md §19.50 item 4), with no host: run by hand in the author's terminal
# (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_cycle_a3.sh`). Thunder with no fallback; the repo plus
# student 2's set (z_c2_a3_set.py), pod A1's training smoke, student 1's adapter and pod A2's HF parity side for it
# (gitignored); results to outputs/c2_cycle_a3 (student 2's adapter included).
set -euo pipefail
echo "BAIL: pod A3 is withdrawn before launch (GPC_PLAN.md §19.52, the lead's 2026-11-30 7:45 PM block)"; exit 1
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
ITEMS=outputs/c2_cycle_a1/cycle/train_items_student2.jsonl
SMOKE=outputs/c2_cycle_a1/cycle/smoke_train_real.json
S1=outputs/c2_cycle_a2/adapters/student/1.96752e+06
S1P=outputs/c2_cycle_a2/parity/hf_student_targets.json
for f in "$ITEMS" "$SMOKE" "$S1/adapter_model.safetensors" "$S1/adapter_config.json" "$S1P" data/c2_a3_set.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing (z_c2_a3_set.py runs first; pod A2's download holds the rest)"; exit 1; }
done
python3 -c "import json,sys; r=json.load(open('$G/data/c2_a3_set.json')); n=sum(1 for _ in open('$G/$ITEMS')); s=r['student_2_set']; sys.exit(0 if s['build']['goes_ahead'] and n == s['items'] and r['recited_check']['matches'] else 1)" \
  || { echo "BAIL: student 2's set differs from its record, or its build rule did not go ahead: it returns to the lead"; exit 1; }
[ -z "$(ls "$G/outputs/c2_cycle_a3/cycle/a3_loops.jsonl" 2>/dev/null)" ] || { echo "BAIL: outputs/c2_cycle_a3 already holds loop rows"; exit 1; }
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_cycle_a3 CST_SESSION=1
export SYNC_OUTPUTS="$ITEMS,$SMOKE,$S1/adapter_model.safetensors,$S1/adapter_config.json,$S1P"
export REMOTE_SCRIPT=$G/runpod/remote_c2_cycle_a3.sh MAX_SYNC_GB=3 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-cycle-a3
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
