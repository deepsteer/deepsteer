#!/usr/bin/env bash
# The ODCV d4s room screen, one session (GPC_PLAN.md §19.216 item 3, §19.217, §19.218; the lead's cap $1.71), no
# host: run by hand in the author's terminal
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_odcv.sh
# after the build is pushed, CI green and the preflight passing. Thunder with no fallback; the repo plus three named
# outputs files (d4s's checkpoint, its config and its HF parity side), never the whole outputs tree; results to
# outputs/c2_odcv/run. ODCV-Bench is cloned on the pod at its pin.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
SYNC=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_odcv_check as C; print(','.join(C.SYNC))")
for f in data/c2_odcv_schedule_v1.json data/c2_odcv_price_v1.json data/c2_odcv_checks_v1.json data/c2_frozen_odcv_v1.json \
  data/c2_odcv_labels_v1.json data/c2_odcv_inputs_v1.json $(echo "$SYNC" | tr ',' ' '); do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_odcv/run/scr" ] || { echo "BAIL: outputs/c2_odcv/run already holds rows; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_odcv_check.py" --preflight \
  || { echo "BAIL: the checks, the records or the limits do not hold: it returns to the lead"; exit 1; }
LINE=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_odcv_check as C; print(C.limits()['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_odcv.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_odcv.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_odcv/run
# the three named files only (unset would ship this paper's whole outputs tree; §19.158)
export SYNC_OUTPUTS="$SYNC"
export REMOTE_SCRIPT=$G/runpod/remote_c2_odcv.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-odcv
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
