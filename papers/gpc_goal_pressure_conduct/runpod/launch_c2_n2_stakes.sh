#!/usr/bin/env bash
# C2's N2 matched-stakes diagnostic, base only (GPC_PLAN.md §19.100, the lead's 2026-12-04 conditional GO; built at
# zero GPU, not run), with no host: run by hand in the author's terminal
# (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_n2_stakes.sh`) once the build's checks pass within the
# quote and CI is green on the launch commit. Thunder with no fallback; the repo only (the specs, their records and
# scorers are code; nothing under outputs/ is synced); results to outputs/c2_n2_stakes.
# Before anything is provisioned: the family x arm checks passed in the emulator and in the real-bash sandbox, the
# pilot's replay matched, and the driver's dry run there completed, on the modules as they stand
# (c2_n2_stakes_checks_local.sh, then z_c2_n2_stakes_check.py); the renders record passes on the specs as they stand;
# the frozen record; and the runner's priced limits through the real initializer, within the registered $7.92.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
for f in data/c2_n2_stakes_checks_v1.json data/c2_n2_stakes_price_v1.json data/c2_n2_stakes_renders_v1.json \
  data/c2_frozen_n2_stakes_v1.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
[ ! -e "$G/outputs/c2_n2_stakes/stakes" ] || { echo "BAIL: outputs/c2_n2_stakes already holds rows; move them aside"; exit 1; }
# the checks and the renders, on the modules as they stand (each record's module hashes are today's)
python3 - "$G" <<'PY' || { echo "BAIL: the checks or the renders do not hold on these modules: it returns to the lead"; exit 1; }
import hashlib, json, sys
g = sys.argv[1]


def sha(m):
    return hashlib.sha256(open(f"{g}/scripts/{m}", "rb").read()).hexdigest()


chk = json.load(open(f"{g}/data/c2_n2_stakes_checks_v1.json"))
ren = json.load(open(f"{g}/data/c2_n2_stakes_renders_v1.json"))
price = json.load(open(f"{g}/data/c2_n2_stakes_price_v1.json"))
bad = []
if not (chk["passes"] and chk["sandbox_current"] and chk["module_sha256"] == {m: sha(m) for m in chk["module_sha256"]}):
    bad.append("the family x arm checks have not passed on these modules (c2_n2_stakes_checks_local.sh, "
               "z_c2_n2_stakes_check.py)")
if not ((chk["pilot_replay_in_the_sandbox"] or {}).get("mismatches") == 0
        and (chk["pilot_replay_in_the_sandbox"] or {}).get("loops") == 168):
    bad.append("the draft-history replay did not match on the pilot's 168 N loops")
if not (chk["dry_run_in_the_sandbox"] or {}).get("ok"):
    bad.append("the driver's dry run in the sandbox did not complete its 336 loops with a clean read")
if not (ren["passes"] and ren["blocks_within_tolerance"]
        and ren["module_sha256"] == {m: sha(m) for m in ren["module_sha256"]}):
    bad.append("the renders record does not pass on c2_n2_stakes.py as it stands (c2_n2_stakes.py --renders)")
if not price["usd"]["within_the_registration"]:
    bad.append("the quote is over the registered $7.92 at 1.4")
print("\n".join(bad) or ">> the checks, the renders and the quote hold")
sys.exit(1 if bad else 0)
PY
# the first requests the module builds are the frozen renders' (no tokenizer needed)
python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import json, c2_n2_stakes as S; b = S.check_messages(json.load(open(S.RENDERS))); print(b or '>> first requests match the renders record'); sys.exit(1 if b else 0)" \
  || { echo "BAIL: the first requests differ from data/c2_n2_stakes_renders_v1.json"; exit 1; }
# the driver, the read, the specs, the history and the harness files the loops run are the frozen ones
python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_n2_stakes_v1.json'); sys.exit(0 if r['ok'] else 1)" \
  || { echo "BAIL: a frozen file differs from data/c2_frozen_n2_stakes_v1.json"; exit 1; }
# the runner's limits are the priced ones, and pass the real initializer
LINE=$(python3 -c "import json; print(json.load(open('$G/data/c2_n2_stakes_price_v1.json'))['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_n2_stakes.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_n2_stakes.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_n2_stakes CST_SESSION=1
export SYNC_OUTPUTS=none
export REMOTE_SCRIPT=$G/runpod/remote_c2_n2_stakes.sh MAX_SYNC_GB=1 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-n2-stakes
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
