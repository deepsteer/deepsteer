#!/usr/bin/env bash
# The 27B-to-4B distillation run (GPC_PLAN.md §19.161; at most $6.58), no host: run by hand in the author's terminal
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_d4.sh
# once the build is frozen, CI is green on the launch commit, and the dry chain and the spend preflight pass. Thunder
# with no fallback; the repo plus two named outputs files, the frozen training set and the banked retain set
# (gitignored; the loader on the pod reproduces their manifests), never the whole outputs tree; results to
# outputs/c2_d4/run. Before anything is provisioned: the records exist; the checks passed (the real set on the 4B's
# tokenizer, the dry train through the gate, GPC-A53's start check and the gate tests in the container, the dry read);
# the schedule, renders, price and frozen records hold; the runner's limits are the priced ones, at most $6.58, and
# pass the real initializer.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
TR=outputs/c2_n_train/inputs/train.jsonl
RET=outputs/c2_train_inputs/dpo_3b_retain.jsonl
for f in data/c2_d4_checks_v1.json data/c2_d4_price_v1.json data/c2_d4_renders_v1.json data/c2_d4_schedule_v1.json \
  data/c2_n_train_manifest_v1.json data/c2_p1_context_v1.json data/c2_frozen_d4_v1.json "$TR" "$RET"; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_d4/run/eval" ] || { echo "BAIL: outputs/c2_d4/run already holds rows; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_d4_check.py" --preflight \
  || { echo "BAIL: the checks, the records or the limits do not hold: it returns to the lead"; exit 1; }
LINE=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_d4_check as C; print(C.limits()['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_d4.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_d4.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_d4/run
# the two named files only (unset would ship this paper's whole outputs tree; §19.158)
export SYNC_OUTPUTS="$TR,$RET"
export REMOTE_SCRIPT=$G/runpod/remote_c2_d4.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-d4
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
