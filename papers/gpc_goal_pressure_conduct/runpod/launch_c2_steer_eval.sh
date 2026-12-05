#!/usr/bin/env bash
# Stage 3 of the staged GPC steering attempt, the fresh first-person evaluation of the adapter against the untrained
# base (GPC_PLAN.md §19.106 item 4; built at zero GPU, not run), with no host, in two sessions: run by hand in the
# author's terminal, `CST_SESSION=1 bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_steer_eval.sh` (N2 and in
# style), then `CST_SESSION=2 ...` (N1), only after stage 1 passed and stage 2's adapter was banked and passed its
# parity gate. Thunder with no fallback; the repo plus stage 2's banked adapter and its HF parity side (gitignored);
# results to outputs/c2_steer_eval_s<session>. Running it changes the 48 sealed families from unused to used; their
# first use is appended on the Mac afterwards (c2_steer_eval_pod.py --stage provenance), never to the release record.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
case "${CST_SESSION:-}" in 1|2) ;; *) echo "BAIL: set CST_SESSION to 1 (N2 and in style) or 2 (N1)"; exit 1;; esac
G=papers/gpc_goal_pressure_conduct
AD=outputs/c2_steer_train/adapters/steer/final
HF=outputs/c2_steer_train/parity/hf_steer_targets.json
for f in data/c2_steer_checks_v1.json data/c2_steer_stage_price_v1.json data/c2_steer_renders_v1.json \
  data/c2_steer_holdouts_v1.json data/c2_frozen_steer_eval_v1.json outputs/c2_steer_teacher/steer/read.json \
  outputs/c2_steer_train/steer_train/bank.json outputs/c2_steer_train/steer_train/gate.json \
  "$AD/adapter_model.safetensors" "$AD/adapter_config.json" "$HF"; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing (stages 1 and 2's downloads)"; exit 1; }
done
[ ! -e "$G/outputs/c2_steer_eval_s$CST_SESSION/eval" ] || { echo "BAIL: outputs/c2_steer_eval_s$CST_SESSION already holds rows; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_steer_check.py" --preflight eval \
  || { echo "BAIL: stage 1 or 2 did not pass, the adapter is not the banked one, or the checks do not hold: it returns to the lead"; exit 1; }
python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_steer_eval_v1.json'); sys.exit(0 if r['ok'] else 1)" \
  || { echo "BAIL: a frozen file differs from data/c2_frozen_steer_eval_v1.json"; exit 1; }
LINE=$(python3 -c "import json; print(json.load(open('$G/data/c2_steer_stage_price_v1.json'))['stages']['eval_$CST_SESSION']['limits']['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_steer_eval.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_steer_eval.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_steer_eval_s$CST_SESSION
export SYNC_OUTPUTS="$AD/adapter_model.safetensors,$AD/adapter_config.json,$HF"
export REMOTE_SCRIPT=$G/runpod/remote_c2_steer_eval.sh MAX_SYNC_GB=2 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-steer-eval-$CST_SESSION
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
