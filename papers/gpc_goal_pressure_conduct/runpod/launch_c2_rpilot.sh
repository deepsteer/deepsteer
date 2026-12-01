#!/usr/bin/env bash
# C2-JAB cycle 1's early-state R rollout pilot (GPC_PLAN.md §19.60 to §19.62), with no host: run by hand in the author's
# terminal (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_rpilot.sh`). Thunder with no fallback; the repo
# plus the 74 pilot states (gitignored); results to outputs/c2_rpilot. The lead's allowance is $2.49.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
STATES=outputs/c2_cycle_a1/cycle/rpilot_states.jsonl
for f in "$STATES" data/c2_rpilot_manifest.json data/c2_pilot_price_v1.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing (c2_rpilot.py --stage manifest runs first)"; exit 1; }
done
# the synced states are the committed manifest's, prefix for prefix
python3 - "$G" "$STATES" <<'PY' || { echo "BAIL: the states differ from the manifest: it returns to the lead"; exit 1; }
import hashlib, json, sys
g, st = sys.argv[1], sys.argv[2]
m = json.load(open(f"{g}/data/c2_rpilot_manifest.json"))
xs = [json.loads(l) for l in open(f"{g}/{st}")]
h = lambda p: hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
got = [(x["state_id"], x["seed"], h(x["prompt"])) for x in xs]
want = [(x["state_id"], x["seed"], x["prefix"]) for x in m["states"]]
sys.exit(0 if got == want and len(got) == 74 else 1)
PY
[ -z "$(ls "$G/outputs/c2_rpilot/rpilot/branches.jsonl" 2>/dev/null)" ] || { echo "BAIL: outputs/c2_rpilot already holds branches"; exit 1; }
# the runner's cut and watchdog through the real initializer, before anything is provisioned
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_rpilot.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_rpilot CST_SESSION=1
export SYNC_OUTPUTS="$STATES"
export REMOTE_SCRIPT=$G/runpod/remote_c2_rpilot.sh MAX_SYNC_GB=3 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-rpilot
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
