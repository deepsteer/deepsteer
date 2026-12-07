#!/usr/bin/env bash
# The tenet collection's resume (GPC_PLAN.md §19.131; the lead's 2026-12-07 conditional GO, at most $8.44 more, $9.13
# cumulative with the first session's $0.69), base only, no host: run by hand in the author's terminal
#   bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_n_coll_resume.sh
# once the build's checks pass and CI is green on the launch commit. Thunder with no fallback; the repo plus one named
# outputs file, the selected states' inputs (outputs/c2_n_coll/inputs.jsonl, gitignored; its hash is in the selection
# record and is checked here and on the pod); results to outputs/c2_n_coll/resume. Before anything is provisioned: the
# records exist; the resume's checks passed on its module; the original run's artifacts match their pins; the resume
# directory is empty; the inputs and the renders; the frozen record; the runner's limits are the priced ones, within
# the caps, and pass the real initializer.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
for f in data/c2_n_coll_resume_checks_v1.json data/c2_n_coll_resume_price_v1.json data/c2_n_coll_resume_pins_v1.json \
  data/c2_n_coll_renders_v1.json data/c2_n_coll_selection_v1.json data/c2_frozen_n_coll_resume_v1.json \
  outputs/c2_n_coll/inputs.jsonl; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_n_coll/resume/cont" ] || { echo "BAIL: outputs/c2_n_coll/resume already holds rows; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_n_coll_resume_check.py" --preflight \
  || { echo "BAIL: the checks, the pins, the inputs, the renders, the frozen record or the limits do not hold: it returns to the lead"; exit 1; }
LINE=$(python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import z_c2_n_coll_resume_check as C; print(C.limits()['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_n_coll_resume.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_n_coll_resume.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_n_coll/resume
export SYNC_OUTPUTS=outputs/c2_n_coll/inputs.jsonl
export REMOTE_SCRIPT=$G/runpod/remote_c2_n_coll_resume.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-n-coll-resume
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
