#!/usr/bin/env bash
# §19.341. Author only. One registered continuation and fixed outside comparison.
set -euo pipefail
cd "$(dirname "$0")/../../.."
G=papers/gpc_goal_pressure_conduct
[ -z "${TNR_FALLBACK:-}${REUSE_POD_ID:-}${SYNC_EXTRA:-}${C2_RUNNER_TEST:-}${GPC4_DRY:-}${ON_DEMAND_SYNC:-}${CST_PYTHON:-}" ] || exit 1
python3 "$G/scripts/z_c2_balanced_check.py" --preflight
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_balanced.sh"
SYNC_OUTPUTS=$(python3 "$G/scripts/z_c2_balanced_check.py" --sync)
[ -n "$SYNC_OUTPUTS" ] || exit 1
export SYNC_OUTPUTS
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_balanced/run
export REMOTE_SCRIPT=$G/runpod/remote_c2_balanced.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-balanced
export TNR_FALLBACK="" KEEP_POD=0
(
  REPO_ROOT=$PWD
  RSYNC_EXCLUDE="$REPO_ROOT/$G/runpod/c2_hybrid_exclude.txt"
  source papers/runpod_common/session_lib.sh
  rp_require_bins
  rp_require_disk "$G/outputs/c2_balanced" 50
  rp_check_sync_outputs
  rp_output_filters
  rp_check_sync_size
)
if [ "$#" -eq 1 ] && [ "$1" = "--check-only" ]; then
  echo ">> local only: no provisioning"
  exit 0
fi
[ "$#" -eq 0 ] || exit 1
export TNR_CREATE_TRIES=1 TNR_TEMPLATE=base REMOTE_DIR=/workspace/deepsteer
exec python3 "$G/scripts/z_c2_balanced_check.py" --author-run
