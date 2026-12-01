#!/usr/bin/env bash
# C2-JAB cycle 1's sampling pod (GPC_PLAN.md §19.52 item 2, the addendum's A and B; §19.53), with no host: run by hand
# in the author's terminal (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_sample.sh`). Thunder with no
# fallback; the repo plus the 156 states (c2_sample.py --stage states; gitignored); results to outputs/c2_sample.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
STATES=outputs/c2_cycle_a1/cycle/sample_states.jsonl
for f in "$STATES" data/c2_sample_states.json data/c2_sample_price_v1.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing (c2_sample.py --stage states runs first)"; exit 1; }
done
python3 -c "import json,sys; r=json.load(open('$G/data/c2_sample_states.json')); n=sum(1 for _ in open('$G/$STATES')); sys.exit(0 if n == r['states'] == 156 else 1)" \
  || { echo "BAIL: the states differ from their record: it returns to the lead"; exit 1; }
[ -z "$(ls "$G/outputs/c2_sample/sample/samples.jsonl" 2>/dev/null)" ] || { echo "BAIL: outputs/c2_sample already holds samples"; exit 1; }
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_sample CST_SESSION=1
export SYNC_OUTPUTS="$STATES"
export REMOTE_SCRIPT=$G/runpod/remote_c2_sample.sh MAX_SYNC_GB=3 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-sample
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
