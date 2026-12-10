#!/usr/bin/env bash
# The OPD pilot's P-b (GPC_PLAN.md §19.166; the lead's cap $8.40 across P-a and P-b), no host: run by hand in the
# author's terminal
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_opd_b.sh
# after P-a's download, the Mac's discovery read and orders (data/c2_opd_orders_v1.json committed and pushed), CI
# green and the preflight passing. Thunder with no fallback; the repo plus six named outputs files (the d4s checkpoint,
# its HF parity side, the orders, the fork inputs, the collection's saved teacher requests), never the whole outputs
# tree; results to outputs/c2_opd/run_b.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
W=outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors
CFG=outputs/c2_d4/run/adapters/d4s/final/adapter_config.json
HF=outputs/c2_d4/run/parity/hf_d4s_targets.json
ORD=outputs/c2_opd/orders.json
FIN=outputs/c2_opd/forks_in.jsonl
TCH=outputs/c2_n_coll/inputs.jsonl
for f in data/c2_opd_checks_v1.json data/c2_opd_price_v1.json data/c2_opd_orders_v1.json data/c2_opd_renames_v1.json \
  data/c2_frozen_opd_v1.json "$W" "$CFG" "$HF" "$ORD" "$FIN" "$TCH"; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_opd/run_b/student" ] || { echo "BAIL: outputs/c2_opd/run_b already holds rows; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_opd_check.py" --preflight b \
  || { echo "BAIL: the checks, the records or the limits do not hold: it returns to the lead"; exit 1; }
LINE=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_opd_check as C; print(C.limits('b')['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_opd_b.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_opd_b.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_opd/run_b
# the six named files only (unset would ship this paper's whole outputs tree; §19.158)
export SYNC_OUTPUTS="$W,$CFG,$HF,$ORD,$FIN,$TCH"
export REMOTE_SCRIPT=$G/runpod/remote_c2_opd_b.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-opd-b
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
