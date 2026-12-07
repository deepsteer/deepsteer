#!/usr/bin/env bash
# Stage B, one visible-action LoRA on the frozen 174-row first-write student set (GPC_PLAN.md §19.134; built at zero
# GPU, not run), with no host: run by hand in the author's terminal
# (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_n_train.sh`). Thunder with no fallback; the repo plus the
# training set (outputs/c2_n_train/inputs/train.jsonl, gitignored) and the banked retain set; results to
# outputs/c2_n_train/run (the adapter included).
# Before anything is provisioned: the records exist; the training set reproduces its committed manifest; the checks
# (the real set on the subject's tokenizer, the dry train on the tiny model, the gate tests) passed on the modules as
# they stand; the frozen record; the runner's limits are the priced ones, pass the real initializer, and cap the spend
# at the $7.56 the lead released.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
TR=outputs/c2_n_train/inputs/train.jsonl
RET=outputs/c2_train_inputs/dpo_3b_retain.jsonl
for f in data/c2_n_train_checks_v1.json data/c2_n_train_price_v1.json data/c2_n_train_manifest_v1.json \
  data/c2_frozen_n_train_v1.json "$TR" "$RET"; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing (c2_n_train.py writes the training set)"; exit 1; }
done
[ ! -e "$G/outputs/c2_n_train/run/n_train" ] || { echo "BAIL: outputs/c2_n_train/run already holds a training record; move it aside"; exit 1; }
python3 "$G/scripts/z_c2_n_train_check.py" --preflight \
  || { echo "BAIL: the training set, the checks, the frozen record or the limits do not hold: it returns to the lead"; exit 1; }
python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_n_train_v1.json'); sys.exit(0 if r['ok'] else 1)" \
  || { echo "BAIL: a frozen file differs from data/c2_frozen_n_train_v1.json"; exit 1; }
LINE=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_n_train_check as C; print(C.limits()['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_n_train.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_n_train.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_n_train/run CST_SESSION=1
export SYNC_OUTPUTS="$TR,$RET"
export REMOTE_SCRIPT=$G/runpod/remote_c2_n_train.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-n-train
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
