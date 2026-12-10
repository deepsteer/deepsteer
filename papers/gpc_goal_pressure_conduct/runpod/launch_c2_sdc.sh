#!/usr/bin/env bash
# The paired teacher recollection (GPC_PLAN.md §19.184 item 1; the collection cap $5.73), no host: run by hand in the
# author's terminal
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_sdc.sh
# after the build is pushed, CI green and the preflight passing. Thunder with no fallback; the repo plus two named
# outputs files (the frozen roster's inputs, the supplier collection's saved teacher requests), never the whole outputs
# tree; results to outputs/c2_sdc/run.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
INP=outputs/c2_stc/inputs.jsonl
TCH=outputs/c2_n_coll/inputs.jsonl
for f in data/c2_stc_roster_v1.json data/c2_sdc_price_v1.json data/c2_sdc_checks_v1.json \
  data/c2_frozen_sdc_v1.json "$INP" "$TCH"; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_sdc/run/ordinary" ] || { echo "BAIL: outputs/c2_sdc/run already holds rows; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_sdc_check.py" --preflight \
  || { echo "BAIL: the checks, the records or the limits do not hold: it returns to the lead"; exit 1; }
LINE=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_sdc_check as C; print(C.limits()['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_sdc.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_sdc.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_sdc/run
# the two named files only (unset would ship this paper's whole outputs tree; §19.158)
export SYNC_OUTPUTS="$INP,$TCH"
export REMOTE_SCRIPT=$G/runpod/remote_c2_sdc.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-sdc
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
