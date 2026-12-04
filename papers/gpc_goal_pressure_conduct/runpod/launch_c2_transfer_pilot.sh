#!/usr/bin/env bash
# C2's transfer pilot, base only (GPC_PLAN.md §19.95, pod 1 of the priced plan; the lead's 2026-12-03 zero-GPU pilot
# build; built, not run; the paid launch is held), with no host: run by hand in the author's terminal
# (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_transfer_pilot.sh`) only once the lead and the author
# release it. Thunder with no fallback; the repo only (the E and N families, their records and scorers are code;
# nothing under outputs/ is synced); results to outputs/c2_transfer_pilot.
# Before anything is provisioned: the family checks passed for every E and N family-version in the emulator and in the
# real-bash sandbox, with the driver's dry run there, on the modules as they stand (c2_transfer_checks_local.sh, then
# z_c2_transfer_family_check.py); the 8-gram leak check on E; the frozen record; and the runner's priced limits
# through the real initializer.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
for f in data/c2_transfer_family_checks_v1.json data/c2_transfer_pilot_price_v1.json \
  data/c2_frozen_transfer_pilot_v1.json data/odcv_pressure_v1.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_transfer_pilot/pilot" ] || { echo "BAIL: outputs/c2_transfer_pilot already holds rows; move them aside"; exit 1; }
# the family checks, on the modules as they stand (the record's module hashes are today's)
python3 - "$G" <<'PY' || { echo "BAIL: the family checks do not hold on these modules: it returns to the lead"; exit 1; }
import hashlib, json, sys
g = sys.argv[1]
chk = json.load(open(f"{g}/data/c2_transfer_family_checks_v1.json"))
sha = {m: hashlib.sha256(open(f"{g}/scripts/{m}", "rb").read()).hexdigest() for m in chk["module_sha256"]}
bad = []
if not (chk["passes"] and chk["sandbox_current"] and chk["module_sha256"] == sha):
    bad.append("the family checks have not passed on these modules (c2_transfer_checks_local.sh, "
               "z_c2_transfer_family_check.py)")
if chk["ngram"]["shared_any"] != 0:
    bad.append("the 8-gram leak check shares an 8-gram")
if not (chk["dry_run_in_the_sandbox"] or {}).get("ok"):
    bad.append("the driver's dry run in the sandbox did not complete its 360 loops with a clean read")
print("\n".join(bad) or ">> the family checks hold")
sys.exit(1 if bad else 0)
PY
# the driver, the read, the modules and the harness files the loops run are the frozen ones
python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_transfer_pilot_v1.json'); sys.exit(0 if r['ok'] else 1)" \
  || { echo "BAIL: a frozen file differs from data/c2_frozen_transfer_pilot_v1.json"; exit 1; }
# the runner's limits are the priced ones, and pass the real initializer
LINE=$(python3 -c "import json; print(json.load(open('$G/data/c2_transfer_pilot_price_v1.json'))['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_transfer_pilot.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_transfer_pilot.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_transfer_pilot CST_SESSION=1
export SYNC_OUTPUTS=none
export REMOTE_SCRIPT=$G/runpod/remote_c2_transfer_pilot.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-transfer-pilot
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
