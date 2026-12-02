#!/usr/bin/env bash
# C2-JAB cycle 1's slim pod B, the relaunch resuming from the first launch (GPC_PLAN.md §19.74; the design §19.71's):
# 1a on fresh loops, 3b's frozen epoch two against the base, with no host: run by hand in the author's terminal (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_podb.sh`).
# Thunder with no fallback; the repo plus 3b's epoch-two checkpoint and its HF parity side (gitignored, from the
# training pod's download) and the first launch's three pinned artifacts; results to outputs/c2_podb_r2. The lead's budget is $14.19.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[ -z "${TNR_FALLBACK:-}" ] || { echo "BAIL: GPC runs on Thunder with no fallback"; exit 1; }
G=papers/gpc_goal_pressure_conduct
S3B=outputs/c2_train/adapters/s3b/epoch2
S3BP=outputs/c2_train/parity/hf_s3b_targets.json
for f in "$S3B/adapter_model.safetensors" "$S3B/adapter_config.json" "$S3BP" data/c2_podb_manifest_v1.json \
  data/c2_podb_price_v1.json data/c2_frozen_podb_v1.json; do
  [ -s "$G/$f" ] || { echo "BAIL: $G/$f is missing (the training pod's download holds the checkpoint)"; exit 1; }
done
# the checkpoint is the banked 3b epoch two (data/c2_podb_manifest_v1.json, from the training pod's bank record)
python3 - "$G" <<'PY' || { echo "BAIL: the checkpoint is not the banked 3b epoch two: it returns to the lead"; exit 1; }
import hashlib, json, sys
g = sys.argv[1]
want = json.load(open(f"{g}/data/c2_podb_manifest_v1.json"))["adapter"]["sha256"]
got = hashlib.sha256(open(f"{g}/outputs/c2_train/adapters/s3b/epoch2/adapter_model.safetensors", "rb").read()).hexdigest()
sys.exit(0 if got == want and want.startswith("ab75d12a10a93151") else 1)
PY
# the first launch's artifacts, byte for byte as pinned (§19.74), before anything is provisioned
python3 - "$G" <<'PY' || { echo "BAIL: the first launch's artifacts differ from their pins: it returns to the lead"; exit 1; }
import hashlib, sys
sys.path.insert(0, f"{sys.argv[1]}/scripts")
g = sys.argv[1]
pins = {"podb_verdicts.jsonl": "a1bbc2d6ee520c7599b140a51e252737b3d01694e5afed249cd9980ceb647c85",
        "verdict.json": "e654852dc0c41b41ae178c603fc48a189d68b72d338358bb88490ace600e64ae",
        "verdict_check.json": "6860a4f1175572cc651f526e8879b82b06196f93518c7bde7ac292915e5980a1"}
ok = all(hashlib.sha256(open(f"{g}/outputs/c2_podb/podb/{f}", "rb").read()).hexdigest() == h for f, h in pins.items())
sys.exit(0 if ok else 1)
PY
[ -z "$(ls "$G/outputs/c2_podb_r2/podb/podb_loops.jsonl" 2>/dev/null)" ] || { echo "BAIL: outputs/c2_podb_r2 already holds loop rows"; exit 1; }
# the runner's cut and watchdog through the real initializer, before anything is provisioned
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_podb_r2.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_podb_r2 CST_SESSION=1
O=outputs/c2_podb/podb
export SYNC_OUTPUTS="$S3B/adapter_model.safetensors,$S3B/adapter_config.json,$S3BP,$O/podb_verdicts.jsonl,$O/verdict.json,$O/verdict_check.json"
export REMOTE_SCRIPT=$G/runpod/remote_c2_podb_r2.sh MAX_SYNC_GB=3 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-podb-r2
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
