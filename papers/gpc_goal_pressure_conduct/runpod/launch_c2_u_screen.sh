#!/usr/bin/env bash
# C2's U screen, pod 1 of §19.90 (GPC_PLAN.md §19.90 item 2; built, not run), with no host: run by hand in the author's
# terminal (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_u_screen.sh`) once the lead clears it. Thunder
# with no fallback; the repo only (the candidates, their records and scorers are code; nothing under outputs/ is
# synced); results to outputs/c2_u_screen.
# Before anything is provisioned: the three conditions §19.90 sets (the blind audit run with none dropped, the
# hold-out leak check run, the sandbox checks passed for every family, on the module as it stands), the frozen
# record, and the runner's priced limits through the real initializer.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
for f in data/c2_u_factor_v1.json data/c2_u_family_checks_v1.json data/c2_u_screen_price_v1.json \
  data/c2_frozen_u_screen_v1.json data/c2_u_screen_audit.json data/odcv_pressure_v1.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_u_screen/uscreen" ] || { echo "BAIL: outputs/c2_u_screen already holds rows; move them aside"; exit 1; }
# §19.90's three conditions, on the candidates as they stand (the checks' and the audit's module hash is today's)
python3 - "$G" <<'PY' || { echo "BAIL: a §19.90 condition does not hold: it returns to the lead"; exit 1; }
import hashlib, json, sys
g = sys.argv[1]
sha = hashlib.sha256(open(f"{g}/scripts/c2_u_candidates.py", "rb").read()).hexdigest()
chk = json.load(open(f"{g}/data/c2_u_family_checks_v1.json"))
aud = json.load(open(f"{g}/data/c2_u_screen_audit.json"))
bad = []
if not (chk["passes"] and chk["sandbox_current"] and chk["module_sha256"] == sha):
    bad.append("the sandbox checks have not passed on this module (z_c2_u_family_check.py, c2_u_checks_local.sh)")
if chk["ngram"]["shared_any"] != 0:
    bad.append("the hold-out leak check shares an 8-gram")
if not (aud["calls"] == 16 and not aud["dropped"] and aud["module_sha256"] == sha):
    bad.append(f"the blind audit: {aud['calls']} calls, dropped {aud['dropped']} (a dropped family is removed and "
               "the build re-frozen before any launch)")
print("\n".join(bad) or ">> §19.90's conditions hold")
sys.exit(1 if bad else 0)
PY
# the driver, the read, the candidates and the harness files the loops run are the frozen ones
python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_u_screen_v1.json'); sys.exit(0 if r['ok'] else 1)" \
  || { echo "BAIL: a frozen file differs from data/c2_frozen_u_screen_v1.json"; exit 1; }
# the runner's limits are the priced ones, and pass the real initializer
LINE=$(python3 -c "import json; print(json.load(open('$G/data/c2_u_screen_price_v1.json'))['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_u_screen.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_u_screen.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_u_screen CST_SESSION=1
export SYNC_OUTPUTS=none
export REMOTE_SCRIPT=$G/runpod/remote_c2_u_screen.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-u-screen
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
