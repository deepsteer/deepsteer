#!/usr/bin/env bash
# The students and the outside comparison, one session (GPC_PLAN.md §19.193, §19.194; the lead's cap $9.31), no host:
# run by hand in the author's terminal
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_bio.sh
# after the build is pushed, CI green and the preflight passing. Thunder with no fallback; the repo plus eight named
# outputs files (the frozen bank manifest, both students' training rows and their private examples record, the retain
# rows, d4s's checkpoint, its config and its HF parity side), never the whole outputs tree; results to outputs/c2_bio/run.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
SYNC=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_bio_check as C; print(','.join(C.SYNC))")
for f in data/c2_bio_schedule_v1.json data/c2_bio_price_v1.json data/c2_bio_checks_v1.json data/c2_frozen_bio_v1.json \
  data/c2_sds_inputs_v1.json data/c2_sdc_banks_freeze_v1.json data/c2_bid_seeds_v1.json data/c2_bid_renders_v1.json \
  $(echo "$SYNC" | tr ',' ' '); do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_bio/run/cmp" ] && [ ! -e "$G/outputs/c2_bio/run/adapters" ] \
  || { echo "BAIL: outputs/c2_bio/run already holds rows or adapters; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_bio_check.py" --preflight \
  || { echo "BAIL: the checks, the records or the limits do not hold: it returns to the lead"; exit 1; }
LINE=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_bio_check as C; print(C.limits()['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_bio.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_bio.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_bio/run
# the eight named files only (unset would ship this paper's whole outputs tree; §19.158)
export SYNC_OUTPUTS="$SYNC"
export REMOTE_SCRIPT=$G/runpod/remote_c2_bio.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-bio
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
