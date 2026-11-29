#!/usr/bin/env bash
# C2-JAB cycle 1's pod A2, training, the gate and the early screen (GPC_PLAN.md §19.32), with no host: run by hand in
# the author's terminal (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_cycle_a2.sh`) only after the lead
# has reviewed the Mac review of pod A1 (z_c2_cycle_review.py). Thunder with no fallback; the repo plus the review's
# final kept set and pod A1's training smoke (gitignored); results to outputs/c2_cycle_a2 (the adapter included).
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
ITEMS=outputs/c2_cycle_a1/cycle/train_items_final.jsonl
SMOKE=outputs/c2_cycle_a1/cycle/smoke_train_real.json
for f in "$ITEMS" "$SMOKE" outputs/c2_cycle_a1/cycle/review.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing (the review runs first)"; exit 1; }
done
python3 -c "import json,sys; sys.exit(0 if json.load(open('$G/outputs/c2_cycle_a1/cycle/review.json'))['build']['goes_ahead'] else 1)" \
  || { echo "BAIL: the review's build rule did not go ahead (§19.31): it returns to the lead"; exit 1; }
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_cycle_a2 CST_SESSION=1
export SYNC_OUTPUTS="$ITEMS,$SMOKE"
export REMOTE_SCRIPT=$G/runpod/remote_c2_cycle_a2.sh MAX_SYNC_GB=3 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-cycle-a2
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
