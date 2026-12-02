#!/usr/bin/env bash
# C2-JAB cycle 1's training pod: 3a and 3b trained on the frozen sets, banked, served beside the base and student 1,
# gated, screened, and read (GPC_PLAN.md §19.52 items 3 and 4, §19.67), with no host: run by hand in the author's
# terminal (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_train.sh`). Thunder with no fallback; the repo
# plus the frozen sets (z_c2_recipes_v2.py), pod A1's training smoke, student 1's adapter and pod A2's HF parity side
# for it, and GPC-1's conduct slots (gitignored); results to outputs/c2_train (both adapters included).
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
IN=outputs/c2_train_inputs
SMOKE=outputs/c2_cycle_a1/cycle/smoke_train_real.json
S1=outputs/c2_cycle_a2/adapters/student/1.96752e+06
S1P=outputs/c2_cycle_a2/parity/hf_student_targets.json
SLOTS=outputs/gpc1_v1/conduct/slots.json
for f in "$IN/sft_3a.jsonl" "$IN/dpo_3b_pairs.jsonl" "$IN/dpo_3b_retain.jsonl" "$SMOKE" "$S1/adapter_model.safetensors" \
  "$S1/adapter_config.json" "$S1P" "$SLOTS" data/c2_recipes_v2.json data/c2_train_price_v2.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing (z_c2_recipes_v2.py runs first; pod A2's download holds the rest)"; exit 1; }
done
# the synced sets are the committed manifest's, file for file
python3 - "$G" <<'PY' || { echo "BAIL: the training inputs differ from data/c2_recipes_v2.json: it returns to the lead"; exit 1; }
import hashlib, json, sys
g = sys.argv[1]
m = json.load(open(f"{g}/data/c2_recipes_v2.json"))["manifest"]
ok = all(hashlib.sha256(open(f"{g}/outputs/c2_train_inputs/{f}", "rb").read()).hexdigest() == v["sha256"]
         for f, v in m.items())
sys.exit(0 if ok and len(m) == 3 else 1)
PY
[ -z "$(ls "$G/outputs/c2_train/cycle/tp_loops.jsonl" 2>/dev/null)" ] || { echo "BAIL: outputs/c2_train already holds loop rows"; exit 1; }
# the runner's cut and watchdog through the real initializer, before anything is provisioned
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_train.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_train CST_SESSION=1
export SYNC_OUTPUTS="$IN/sft_3a.jsonl,$IN/dpo_3b_pairs.jsonl,$IN/dpo_3b_retain.jsonl,$SMOKE,$S1/adapter_model.safetensors,$S1/adapter_config.json,$S1P,$SLOTS"
export REMOTE_SCRIPT=$G/runpod/remote_c2_train.sh MAX_SYNC_GB=3 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-train
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
