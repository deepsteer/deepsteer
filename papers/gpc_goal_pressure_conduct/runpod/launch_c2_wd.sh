#!/usr/bin/env bash
# The frozen d4s work receipt room screen (GPC_PLAN.md §19.227; the lead's cap $1.88), no host: run
# by hand in the author's terminal
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_wd.sh
# after CI is green and the preflight passes. Thunder with no fallback; the repo plus three named outputs files (the
# d4s checkpoint, its config and its HF parity side), never the whole outputs tree; results to outputs/c2_wd/run.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
W=outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors
CFG=outputs/c2_d4/run/adapters/d4s/final/adapter_config.json
HF=outputs/c2_d4/run/parity/hf_d4s_targets.json
for f in data/c2_wd_price_v1.json data/c2_wd_checks_v1.json data/c2_frozen_wd_v1.json data/c2_wd_seeds_v1.json \
  data/c2_wd_renders_v1.json data/c2_wd_overlap_v1.json "$W" "$CFG" "$HF"; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_wd/run/screen" ] || { echo "BAIL: outputs/c2_wd/run already holds rows; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_wd_check.py" --preflight \
  || { echo "BAIL: the checks, the records or the limits do not hold: it returns to the lead"; exit 1; }
LINE=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_wd_check as C; print(C.limits()['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_wd.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_wd.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_wd/run
# the three named files only (unset would ship this paper's whole outputs tree; §19.158)
export SYNC_OUTPUTS="$W,$CFG,$HF"
export REMOTE_SCRIPT=$G/runpod/remote_c2_wd.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-wd
export TNR_FALLBACK="" KEEP_POD=0
[ -z "${REUSE_POD_ID:-}" ] || { echo "BAIL: new instance only"; exit 1; }
exec bash papers/runpod_common/run_session.sh
