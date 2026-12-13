#!/usr/bin/env bash
# §19.231. Author launch only. Six files, including the sealed A59 inputs.
set -euo pipefail
cd "$(dirname "$0")/../../.."
G=papers/gpc_goal_pressure_conduct
[ -z "${TNR_FALLBACK:-}${REUSE_POD_ID:-}${SYNC_EXTRA:-}${C2_RUNNER_TEST:-}${GPC4_DRY:-}" ] || exit 1
python3 "$G/scripts/z_c2_narrative_check.py" --preflight
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_narrative.sh"
SYNC_OUTPUTS=$(python3 "$G/scripts/z_c2_narrative_check.py" --sync)
[ -n "$SYNC_OUTPUTS" ] || exit 1
export SYNC_OUTPUTS
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_narrative/run
export REMOTE_SCRIPT=$G/runpod/remote_c2_narrative.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-narrative
export TNR_FALLBACK="" KEEP_POD=0
[ "$#" -eq 0 ] || exit 1
export TNR_CREATE_TRIES=1
exec python3 "$G/scripts/z_c2_narrative_check.py" --author-run
