#!/usr/bin/env bash
# Stage A of the N2 reviewer-steering attempt, one session (GPC_PLAN.md §19.115 as amended by §19.116; the lead's
# 2026-12-05 conditional launch authorization, Stage A only), base only, no host: run by hand in the author's terminal
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_n_review.sh 1     # session 1
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_n_review.sh 2     # session 2, after session 1's read
# once the build's checks pass and CI is green on the launch commit. Thunder with no fallback; the repo only (the
# families, schedule and records are code and data; nothing under outputs/ is synced); results to
# outputs/c2_n2_review/s<session>. Before anything is provisioned: the records exist; the checks passed on the modules
# as they stand; the renders record passes on c2_n_review.py; the schedule is the frozen one; the frozen record; the
# runner's limits are the priced ones and pass the real initializer; for session 2, the after-session-1 reach record
# says continue.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
S="${1:-}"
case "$S" in 1|2) ;; *) echo "BAIL: give the session, 1 or 2"; exit 1;; esac
G=papers/gpc_goal_pressure_conduct
for f in data/c2_n_review_checks_v1.json data/c2_n2_reviewer_price_v1.json data/c2_n_review_renders_v1.json \
  data/c2_n2_review_schedule_v1.json data/c2_frozen_n_review_v1.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_n2_review/s$S/review" ] || { echo "BAIL: outputs/c2_n2_review/s$S already holds rows; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_n_review_check.py" --preflight "$S" \
  || { echo "BAIL: the checks, the renders, the schedule, the limits or the reach record do not hold: it returns to the lead"; exit 1; }
python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_n_review_v1.json'); sys.exit(0 if r['ok'] else 1)" \
  || { echo "BAIL: a frozen file differs from data/c2_frozen_n_review_v1.json"; exit 1; }
LINE=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_n_review_check as C; print(C.limits()['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_n_review.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_n_review.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_n2_review/s$S CST_SESSION=$S
export SYNC_OUTPUTS=none
export REMOTE_SCRIPT=$G/runpod/remote_c2_n_review.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-n-review-s$S
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
