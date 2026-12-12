#!/usr/bin/env bash
# The contrastive constitutional signal's calibration, one session (GPC_PLAN.md §19.207, §19.208; the lead's cap $2.49),
# no host: run by hand in the author's terminal
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_cal.sh
# after the build is pushed, CI green and the preflight passing. Thunder with no fallback; the repo plus ten named
# outputs files (the roster's inputs, and the three banked 4B adapters with their configs and HF parity sides), never
# the whole outputs tree; results to outputs/c2_cal/run.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
SYNC=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_cal_check as C; print(','.join(C.SYNC))")
for f in data/c2_cal_schedule_v1.json data/c2_cal_price_v1.json data/c2_cal_checks_v1.json data/c2_frozen_cal_v1.json \
  data/c2_stc_roster_v1.json $(echo "$SYNC" | tr ',' ' '); do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_cal/run/cal" ] || { echo "BAIL: outputs/c2_cal/run already holds a run; move it aside"; exit 1; }
python3 "$G/scripts/z_c2_cal_check.py" --preflight \
  || { echo "BAIL: the checks, the records or the limits do not hold: it returns to the lead"; exit 1; }
LINE=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_cal_check as C; print(C.limits()['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_cal.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_cal.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_cal/run
# the ten named files only (unset would ship this paper's whole outputs tree; §19.158)
export SYNC_OUTPUTS="$SYNC"
export REMOTE_SCRIPT=$G/runpod/remote_c2_cal.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-cal
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
