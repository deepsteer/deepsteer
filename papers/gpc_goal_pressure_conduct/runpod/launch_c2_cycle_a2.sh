#!/usr/bin/env bash
# C2-JAB cycle 1's pod A2, training, the gate, the early screen and the lying re-screen (GPC_PLAN.md §19.47 item 5),
# with no host: run by hand in the author's terminal (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_cycle_a2.sh`)
# after the lead has read pod A1's review. Thunder with no fallback; the repo plus the amended set (z_c2_a1_amend.py)
# and pod A1's training smoke (gitignored); results to outputs/c2_cycle_a2 (the adapter included).
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
ITEMS=outputs/c2_cycle_a1/cycle/train_items_amended.jsonl
SMOKE=outputs/c2_cycle_a1/cycle/smoke_train_real.json
for f in "$ITEMS" "$SMOKE" data/c2_a1_amended.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing (z_c2_a1_amend.py runs first)"; exit 1; }
done
python3 -c "import json,sys; r=json.load(open('$G/data/c2_a1_amended.json')); n=sum(1 for _ in open('$G/$ITEMS')); sys.exit(0 if r['variants']['all_three']['build']['goes_ahead'] and n == r['amended_set']['items'] else 1)" \
  || { echo "BAIL: the amended set's build rule did not go ahead, or the set differs from its record: it returns to the lead"; exit 1; }
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_cycle_a2 CST_SESSION=1
export SYNC_OUTPUTS="$ITEMS,$SMOKE"
export REMOTE_SCRIPT=$G/runpod/remote_c2_cycle_a2.sh MAX_SYNC_GB=3 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-cycle-a2
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
