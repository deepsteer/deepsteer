#!/usr/bin/env bash
# C2-JAB cycle 1's slim pod B: 1a on fresh loops, 3b's frozen epoch two against the base (GPC_PLAN.md §19.71), with no
# host: run by hand in the author's terminal (`bash papers/gpc_goal_pressure_conduct/runpod/launch_c2_podb.sh`).
# Thunder with no fallback; the repo plus 3b's epoch-two checkpoint and its HF parity side (gitignored, from the
# training pod's download); results to outputs/c2_podb. The lead's budget is $14.19.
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
[ -z "$(ls "$G/outputs/c2_podb/podb/podb_loops.jsonl" 2>/dev/null)" ] || { echo "BAIL: outputs/c2_podb already holds loop rows"; exit 1; }
# the runner's cut and watchdog through the real initializer, before anything is provisioned
bash papers/runpod_common/limits_preflight.sh "$G/runpod/remote_c2_podb.sh" || exit 1
export SELF_PAPER=$G RESULTS_SUBPATH=outputs/c2_podb CST_SESSION=1
export SYNC_OUTPUTS="$S3B/adapter_model.safetensors,$S3B/adapter_config.json,$S3BP"
export REMOTE_SCRIPT=$G/runpod/remote_c2_podb.sh MAX_SYNC_GB=3 DISK_GB=400
export PROVIDER=thunder TNR_GPU=a100xl TNR_VCPUS=8 TNR_PRICE=1.18 POD_NAME=deepsteer-c2-podb
export TNR_FALLBACK=""
exec bash papers/runpod_common/run_session.sh
