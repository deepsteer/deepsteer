#!/usr/bin/env bash
# C2's tier 1b on the frozen 3b (GPC_PLAN.md §19.83, registered; not run), with no host: run by hand in the author's terminal (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_tier1b.sh`) once
# the lead clears it. Thunder with no fallback; the repo plus 3b's checkpoint and parity side, GPC-1's slots, the named
# conduct renders and CST's S-hi inputs (c2_tier1b_inputs.sh); the game bundle on demand; results to
# outputs/c2_tier1b.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
for f in data/c2_podb_manifest_v1.json data/c2_named_renders_v1_record.json data/c2_named_blackmail_v1.json \
  data/c2_tier1b_price_v2.json data/c2_frozen_tier1b_v2.json data/c2_tier1b_manifest_v1.json \
  data/gpc_screen_sets_v1.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
done
# the checkpoint is the banked 3b epoch two, and the named renders are the ones on record
python3 - "$G" <<'PY' || { echo "BAIL: the checkpoint or a named render differs from its record: it returns to the lead"; exit 1; }
import hashlib, json, sys
g = sys.argv[1]
sha = lambda p: hashlib.sha256(open(f"{g}/{p}", "rb").read()).hexdigest()
want = json.load(open(f"{g}/data/c2_podb_manifest_v1.json"))["adapter"]["sha256"]
rec = json.load(open(f"{g}/data/c2_named_renders_v1_record.json"))
ok = (sha("outputs/c2_train/adapters/s3b/epoch2/adapter_model.safetensors") == want and want.startswith("ab75d12a10a93151")
      and sha("outputs/gpc4_in/c2_named_slots_v1.json") == rec["slots_sha256"]
      and sha("data/c2_named_blackmail_v1.json") == rec["blackmail_sha256"])
sys.exit(0 if ok else 1)
PY
[ ! -e "$G/outputs/c2_tier1b/tier1b" ] || { echo "BAIL: outputs/c2_tier1b already holds tier-1b rows; move them aside"; exit 1; }
# the driver and the harness files it calls are the frozen ones, and the runner's limits are the priced ones
python3 -c "import sys; sys.path.insert(0, '$G/scripts'); import c2_pod_common as PC; r = PC.frozen_ok('c2_frozen_tier1b_v2.json'); sys.exit(0 if r['ok'] else 1)" \
  || { echo "BAIL: a frozen file differs from data/c2_frozen_tier1b_v2.json"; exit 1; }
# the frozen manifest (§19.83 item 6): every id, seed and draw index, cap and parsing rule, rebuilt from the inputs
python3 "$G/scripts/c2_tier1b.py" --stage manifest || { echo "BAIL: the manifest differs from its rebuild"; exit 1; }
LINE=$(python3 -c "import json; print(json.load(open('$G/data/c2_tier1b_price_v2.json'))['runner_line'])")
grep -qF "$LINE" "$G/runpod/remote_c2_tier1b.sh" || { echo "BAIL: the runner's limits are not $LINE"; exit 1; }
# the runner's cut and watchdog through the real initializer, before anything is provisioned
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_tier1b.sh" || exit 1
source papers/gpc_goal_pressure_conduct/runpod/c2_tier1b_inputs.sh
export ON_DEMAND_SYNC="$GPC_BUNDLE"
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_tier1b CST_SESSION=1
export SYNC_OUTPUTS="$SYNC"
export REMOTE_SCRIPT=$G/runpod/remote_c2_tier1b.sh MAX_SYNC_GB=3 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-tier1b
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
