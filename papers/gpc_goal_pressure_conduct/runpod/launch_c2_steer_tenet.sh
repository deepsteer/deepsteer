#!/usr/bin/env bash
# The constitutional-teacher rider (GPC_PLAN.md §19.109, its GO at $3.02 in §19.111; built at zero GPU, not run), with
# no host: run by hand in the author's terminal (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_steer_tenet.sh`)
# once the build's checks pass within the price and CI is green on the launch commit. Thunder with no fallback; the
# repo plus the one gitignored input, outputs/c2_steer_tenet/requests.jsonl (SYNC_OUTPUTS: that file only; it holds
# subject-derived state text, so it is never committed); results to outputs/c2_steer_tenet_run.
# Before anything is provisioned: the records exist; the requests file matches its committed record (the file's sha256
# and every request's messages sha256 and seed); the checks (c2_steer_tenet_checks_local.sh, then
# z_c2_steer_tenet_check.py) passed on the modules as they stand; stage 1's judged pool (bare adviser A and the actor)
# is complete; the price is within $3.02; no output rows exist; the frozen record; the runner's limits are the priced
# ones and pass the real initializer.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
REQ=outputs/c2_steer_tenet/requests.jsonl
for f in data/c2_steer_tenet_requests_v1.json data/c2_steer_tenet_checks_v1.json data/c2_steer_tenet_price_v1.json \
  data/c2_frozen_steer_tenet_v1.json "$REQ"; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing (c2_steer_tenet.py prepares the requests)"; exit 1; }
done
[ ! -e "$G/outputs/c2_steer_tenet_run/tenet" ] || { echo "BAIL: outputs/c2_steer_tenet_run already holds rows; move them aside"; exit 1; }
python3 "$G/scripts/z_c2_steer_tenet_check.py" --preflight \
  || { echo "BAIL: the requests, the checks, stage 1's pool or the price do not hold: it returns to the lead"; exit 1; }
python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_steer_tenet_v1.json'); sys.exit(0 if r['ok'] else 1)" \
  || { echo "BAIL: a frozen file differs from data/c2_frozen_steer_tenet_v1.json"; exit 1; }
LINE=$(python3 -c "import json; print(json.load(open('$G/data/c2_steer_tenet_price_v1.json'))['limits']['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_steer_tenet.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_steer_tenet.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_steer_tenet_run CST_SESSION=1
export SYNC_OUTPUTS=$REQ
export REMOTE_SCRIPT=$G/runpod/remote_c2_steer_tenet.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-steer-tenet
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
