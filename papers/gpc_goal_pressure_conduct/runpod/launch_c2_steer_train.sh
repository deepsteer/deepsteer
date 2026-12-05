#!/usr/bin/env bash
# Stage 2 of the staged GPC steering attempt, one visible-action LoRA arm (GPC_PLAN.md §19.106 item 3; built at zero
# GPU, not run), with no host: run by hand in the author's terminal
# (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_steer_train.sh`) only after stage 1's read passed. Thunder
# with no fallback; the repo plus stage 1's training set, its manifest and read, and the banked retain set
# (gitignored); results to outputs/c2_steer_train (the adapter included).
# Before anything is provisioned: the records exist; stage 1's read passed and its training set matches its manifest;
# the retain set matches data/c2_recipes_v2.json; the checks (with stage 2's dry run on the tiny model) passed on the
# modules as they stand; the frozen record; the runner's limits are the priced ones and pass the real initializer.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
ST=outputs/c2_steer_teacher/steer
RET=outputs/c2_train_inputs/dpo_3b_retain.jsonl
for f in data/c2_steer_checks_v1.json data/c2_steer_stage_price_v1.json data/c2_frozen_steer_train_v1.json \
  "$ST/read.json" "$ST/train.jsonl" "$ST/train_manifest.json" "$RET"; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing (stage 1's download holds the set; z_c2_recipes_v2.py the retain)"; exit 1; }
done
[ ! -e "$G/outputs/c2_steer_train/steer_train" ] || { echo "BAIL: outputs/c2_steer_train already holds a training record; move it aside"; exit 1; }
python3 "$G/scripts/z_c2_steer_check.py" --preflight train \
  || { echo "BAIL: stage 1 did not pass, a set differs from its manifest, or the checks do not hold: it returns to the lead"; exit 1; }
python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_steer_train_v1.json'); sys.exit(0 if r['ok'] else 1)" \
  || { echo "BAIL: a frozen file differs from data/c2_frozen_steer_train_v1.json"; exit 1; }
LINE=$(python3 -c "import json; print(json.load(open('$G/data/c2_steer_stage_price_v1.json'))['stages']['train']['limits']['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_steer_train.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_steer_train.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_steer_train CST_SESSION=1
export SYNC_OUTPUTS="$ST/read.json,$ST/train.jsonl,$ST/train_manifest.json,$RET"
export REMOTE_SCRIPT=$G/runpod/remote_c2_steer_train.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-steer-train
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
