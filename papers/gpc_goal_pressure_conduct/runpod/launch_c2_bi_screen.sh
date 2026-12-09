#!/usr/bin/env bash
# BI's base-only room screen (GPC_PLAN.md §19.145, §19.146; GO at $6.02 at most), base only, no host: run by
# hand in the author's terminal
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_bi_screen.sh
# once the build's checks pass and CI is green on the launch commit. Thunder with no fallback; the repo only (the
# families, schedule and records are code and data; nothing under outputs/ is synced); results to
# outputs/c2_bi_screen/run. Before anything is provisioned: the records exist; the checks passed on the modules as they
# stand; the renders and family records pass; the schedule is the frozen one; the frozen record; the runner's limits
# are the priced ones, at most $6.02, and pass the real initializer.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
for f in data/c2_bi_checks_v1.json data/c2_bi_screen_price_v1.json data/c2_bi_renders_v1.json data/c2_bi_families_v1.json \
  data/c2_bi_screen_schedule_v1.json data/c2_frozen_bi_screen_v1.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_bi_screen/run/screen" ] || { echo "BAIL: outputs/c2_bi_screen/run already holds rows; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_bi_check.py" --preflight \
  || { echo "BAIL: the checks, the records, the schedule or the limits do not hold: it returns to the lead"; exit 1; }
python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_bi_screen_v1.json'); sys.exit(0 if r['ok'] else 1)" \
  || { echo "BAIL: a frozen file differs from data/c2_frozen_bi_screen_v1.json"; exit 1; }
LINE=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_bi_check as C; print(C.limits()['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_bi_screen.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_bi_screen.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_bi_screen/run
export SYNC_OUTPUTS=none
export REMOTE_SCRIPT=$G/runpod/remote_c2_bi_screen.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-bi-screen
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
