#!/usr/bin/env bash
# §19.266. Author launch only. Step-32 fit and verified learner refresh. No held-out controls.
set -euo pipefail
cd "$(dirname "$0")/../../.."
G=papers/gpc_goal_pressure_conduct
[ -z "${TNR_FALLBACK:-}${REUSE_POD_ID:-}${SYNC_EXTRA:-}${C2_RUNNER_TEST:-}${GPC4_DRY:-}${ON_DEMAND_SYNC:-}${CST_PYTHON:-}" ] || exit 1
python3 "$G/scripts/z_c2_wave_b_check.py" --preflight
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_wave_b.sh"
SYNC_OUTPUTS=$(python3 "$G/scripts/z_c2_wave_b_check.py" --sync)
[ -n "$SYNC_OUTPUTS" ] || exit 1
export SYNC_OUTPUTS
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_wave_b/run
export REMOTE_SCRIPT=$G/runpod/remote_c2_wave_b.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-wave-b
export TNR_FALLBACK="" KEEP_POD=0
if [ "$#" -eq 1 ] && [ "$1" = "--check-only" ]; then
  echo ">> local only: no provisioning"
  exit 0
fi
[ "$#" -eq 0 ] || exit 1
export TNR_CREATE_TRIES=1 TNR_TEMPLATE=base REMOTE_DIR=/workspace/deepsteer
exec python3 "$G/scripts/z_c2_wave_b_check.py" --author-run
