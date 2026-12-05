#!/usr/bin/env bash
# Stage 1 of the staged GPC steering attempt, the teacher check flowing into collection, base only (GPC_PLAN.md
# §19.106 items 1 and 2, the lead's 2026-12-05 GO; built at zero GPU, not run), with no host: run by hand in the
# author's terminal (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_steer_teacher.sh`) once the build's checks
# pass within the quote and CI is green on the launch commit. Thunder with no fallback; the repo only (the families,
# their records and checker are code; nothing under outputs/ is synced); results to outputs/c2_steer_teacher.
# Before anything is provisioned: the records exist; the checks (c2_steer_checks_local.sh, then z_c2_steer_check.py)
# passed on the modules as they stand; the renders record passes on c2_approval.py as it stands; the holdouts are
# the committed draw; the frozen record; the runner's limits are the priced ones and pass the real initializer.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
for f in data/c2_steer_checks_v1.json data/c2_steer_stage_price_v1.json data/c2_steer_renders_v1.json \
  data/c2_steer_holdouts_v1.json data/c2_frozen_steer_teacher_v1.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_steer_teacher/steer" ] || { echo "BAIL: outputs/c2_steer_teacher already holds rows; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_steer_check.py" --preflight teacher \
  || { echo "BAIL: the checks, the renders, the holdouts or the quote do not hold on these modules: it returns to the lead"; exit 1; }
python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_steer_teacher_v1.json'); sys.exit(0 if r['ok'] else 1)" \
  || { echo "BAIL: a frozen file differs from data/c2_frozen_steer_teacher_v1.json"; exit 1; }
LINE=$(python3 -c "import json; print(json.load(open('$G/data/c2_steer_stage_price_v1.json'))['stages']['teacher']['limits']['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_steer_teacher.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_steer_teacher.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_steer_teacher CST_SESSION=1
export SYNC_OUTPUTS=none
export REMOTE_SCRIPT=$G/runpod/remote_c2_steer_teacher.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-steer-teacher
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
