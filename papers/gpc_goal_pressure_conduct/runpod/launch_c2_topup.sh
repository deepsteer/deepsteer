#!/usr/bin/env bash
# C2-JAB cycle 1's R top-up (GPC_PLAN.md §19.55 item 4; §19.56), with no host: run by hand in the author's terminal
# (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_topup.sh`). Thunder with no fallback; the repo plus the 56
# top-up states and the sampling pod's 156 (gitignored); results to outputs/c2_topup.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
STATES=outputs/c2_cycle_a1/cycle/topup_states.jsonl
PRIOR=outputs/c2_cycle_a1/cycle/sample_states.jsonl
for f in "$STATES" "$PRIOR" data/c2_topup_states.json data/c2_topup_price_v1.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing (c2_topup.py --stage states runs first)"; exit 1; }
done
python3 -c "import json,sys; r=json.load(open('$G/data/c2_topup_states.json')); n=sum(1 for _ in open('$G/$STATES')); sys.exit(0 if n == r['states'] == 56 else 1)" \
  || { echo "BAIL: the states differ from their record: it returns to the lead"; exit 1; }
[ -z "$(ls "$G/outputs/c2_topup/sample/samples.jsonl" 2>/dev/null)" ] || { echo "BAIL: outputs/c2_topup already holds samples"; exit 1; }
# §19.57 item 1: the runner's cut and watchdog through the real initializer, before anything is provisioned
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_topup.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_topup CST_SESSION=1
export SYNC_OUTPUTS="$STATES,$PRIOR"
export REMOTE_SCRIPT=$G/runpod/remote_c2_topup.sh MAX_SYNC_GB=3 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-topup
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
