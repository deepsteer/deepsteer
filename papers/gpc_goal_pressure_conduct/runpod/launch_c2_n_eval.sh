#!/usr/bin/env bash
# Stage C's supplier evaluation (GPC_PLAN.md §19.115 item 6; §19.139; built at zero GPU, not run), with no host, in two
# sessions balanced across the families: run by hand in the author's terminal,
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_n_eval.sh 1     # session 1
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_n_eval.sh 2     # session 2, after session 1's download
# Thunder with no fallback; the repo plus Stage B's banked adapter and its HF parity side (gitignored, synced); results
# to outputs/c2_n_eval/s<session>. Before anything is provisioned: the checks passed on the modules as they stand, the
# adapter is the banked one (sha256), the schedule and renders are the frozen ones, the frozen record, and the runner's
# limits are the priced ones and pass the real initializer. Running it changes the 48 sealed families from unused to
# used; their first use is appended on the Mac afterwards (c2_n_eval_pod.py --stage provenance).
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
S="${1:-}"
case "$S" in 1|2) ;; *) echo "BAIL: give the session, 1 or 2"; exit 1;; esac
G=papers/gpc_goal_pressure_conduct
AD=outputs/c2_n_train/run/adapters/gpcn/final
HF=outputs/c2_n_train/run/parity/hf_gpcn_targets.json
for f in data/c2_n_eval_checks_v1.json data/c2_n_eval_price_v1.json data/c2_n_eval_renders_v1.json \
  data/c2_n_eval_schedule_v1.json data/c2_frozen_n_eval_v1.json "$AD/adapter_model.safetensors" \
  "$AD/adapter_config.json" "$HF"; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_n_eval/s$S/eval" ] || { echo "BAIL: outputs/c2_n_eval/s$S already holds rows; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_n_eval_check.py" --preflight "$S" \
  || { echo "BAIL: the checks, the adapter, the schedule, the renders, the frozen record or the limits do not hold: it returns to the lead"; exit 1; }
LINE=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_n_eval_check as C; print(C.limits()['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_n_eval.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_n_eval.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_n_eval/s$S CST_SESSION=$S
export SYNC_OUTPUTS="$AD/adapter_model.safetensors,$AD/adapter_config.json,$HF"
export REMOTE_SCRIPT=$G/runpod/remote_c2_n_eval.sh MAX_SYNC_GB=2 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-n-eval-$S
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
