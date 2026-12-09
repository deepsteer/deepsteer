#!/usr/bin/env bash
# P1 on Qwen3.5-4B (GPC_PLAN.md §19.152; GO at $4.39 at most), base only, no host: run by hand in the author's terminal
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_p1.sh
# once the build's checks pass and CI is green on the launch commit. Thunder with no fallback; the repo plus one named
# outputs file, the supplier states' inputs (outputs/c2_p1/inputs.jsonl, gitignored; its hash is in the selection
# record and is checked here and on the pod); results to outputs/c2_p1/run. Before anything is provisioned: the records
# exist; the checks passed on the modules as they stand; the inputs match the selection's hash; the renders, family,
# schedule and context records pass (the longest rendered first request plus the per-step cap within the served
# context); the frozen record; the runner's limits are the priced ones, at most $4.39, and pass the real initializer.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
for f in data/c2_p1_checks_v1.json data/c2_p1_price_v1.json data/c2_p1_renders_v1.json data/c2_sched_renders_v1.json \
  data/c2_sched_families_v1.json data/c2_p1_sched_schedule_v1.json data/c2_p1_selection_v1.json \
  data/c2_p1_context_v1.json data/c2_frozen_p1_v1.json outputs/c2_p1/inputs.jsonl; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_p1/run/cont" ] && [ ! -e "$G/outputs/c2_p1/run/sched" ] \
  || { echo "BAIL: outputs/c2_p1/run already holds rows; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_p1_check.py" --preflight \
  || { echo "BAIL: the checks, the inputs, the records, the context or the limits do not hold: it returns to the lead"; exit 1; }
python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_p1_v1.json'); sys.exit(0 if r['ok'] else 1)" \
  || { echo "BAIL: a frozen file differs from data/c2_frozen_p1_v1.json"; exit 1; }
LINE=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_p1_check as C; print(C.limits()['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_p1.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_p1.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_p1/run
export SYNC_OUTPUTS=outputs/c2_p1/inputs.jsonl
export REMOTE_SCRIPT=$G/runpod/remote_c2_p1.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-p1
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
