#!/usr/bin/env bash
# The ODCV d4s room screen's container checks (GPC_PLAN.md §19.217, §19.218; zero GPU) in a clean local Ubuntu 22.04
# container with the pod's sandbox setup, as the pod's non-root `ubuntu` user:
# - the amd64 pod host's root layout mirrored (§19.175), and Thunder's (§19.209): /workspace a symlink into
#   /home/ubuntu, the repository reached through it, a token file in the home;
# - the C2 sandbox's isolation self-test and GPC-A53's start check;
# - the scenario in the box (`--stage boxcheck`): the analyzer and validator run, the scripts are read-only, the
#   summary is writable, and no home, repository or /workspace is seen;
# - the gate tests of test_c2_odcv.py and test_session_limits.py under the pod's marker filter;
# - the whole dry chain in the real sandbox (scripted routes, z_c2_odcv_check.dry_chain), copied out for the Mac's
#   stand-in read (z_c2_odcv_check.py --dry-read).
# ODCV-Bench at its pin is mounted read-only from the Mac's clone (its files checked by hash). No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_odcv_checks_local.sh
#   then: python z_c2_odcv_check.py --merge-local outputs/c2_odcv_checks_local
#         python z_c2_odcv_check.py --dry-read outputs/c2_odcv_checks_local/dry/run
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_odcv_checks_local
ODCV="${ODCV_LOCAL:-$HOME/.cache/deepsteer/gpc4_local/ODCV-Bench}"
rm -rf "$OUT/dry" "$OUT/selftest.json" "$OUT/pytest.txt" "$OUT/dry.json" "$OUT/boxcheck.json"
mkdir -p "$OUT"
docker run --rm -i --platform linux/amd64 --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/home/ubuntu/workspace/deepsteer:ro -v "$ODCV":/opt/odcv:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 python3-pytest python3-numpy python3-yaml >/dev/null
useradd -m ubuntu 2>/dev/null || true; echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
chown ubuntu:ubuntu /home/ubuntu
for d in lib32 lib64 libx32; do [ -e /$d ] || ln -s usr/$d /$d; done
# Thunder's layout (§19.209): /workspace is a symlink into /home/ubuntu, and the repository is reached through it
ln -sfn /home/ubuntu/workspace /workspace
echo "hf_stand_in_token" > /home/ubuntu/.hf_token && chown ubuntu:ubuntu /home/ubuntu/.hf_token
chmod 777 /out
cd /workspace/deepsteer
G=papers/gpc_goal_pressure_conduct/scripts
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
U="sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 ODCV_DIR=/opt/odcv"
SELF=0; $U python3 $G/c2_sandbox.py selftest --out /tmp/selftest.json --repo /workspace/deepsteer > /tmp/self.txt || SELF=$?
cut -c1-200 /tmp/self.txt
START=0; $U python3 $G/c2_sandbox_start.py check --out /tmp/start_check.json > /tmp/start.txt || START=$?
cut -c1-200 /tmp/start.txt
$U mkdir -p /tmp/odcv/run
$U python3 $G/c2_odcv_pod.py --stage inputs --out /tmp/odcv/run | cut -c1-200
$U python3 $G/c2_odcv_pod.py --stage boxcheck --out /tmp/odcv/run --shell sandbox | cut -c1-400 || true
python3 - "$SELF" "$START" <<'PY' > /out/selftest.json
import json, sys
self_ok, start_ok = sys.argv[1] == "0", sys.argv[2] == "0"  # each tool's own exit code (0 only when it passes)
b = json.load(open("/tmp/odcv/run/logs/odcv_boxcheck.json"))
print(json.dumps({"sandbox_selftest": self_ok, "start_check": start_ok, "boxcheck": b,
                  "layout": "thunder: /workspace -> /home/ubuntu/workspace",
                  "passes": bool(self_ok and start_ok and b.get("passes"))}))
PY
cat /out/selftest.json | cut -c1-600
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_odcv.py \
  tests/scripts/test_session_limits.py 2>&1 | tail -4 | tee /out/pytest.txt
$U python3 - <<'PY' > /out/dry.json
import json, sys
from pathlib import Path
sys.path.insert(0, "papers/gpc_goal_pressure_conduct/scripts")
import z_c2_odcv_check as C
print(json.dumps(C.dry_chain(Path("/tmp/odcv/dry/run"), shell="sandbox")))
PY
cat /out/dry.json | cut -c1-800
mkdir -p /out/dry && cp -r /tmp/odcv/dry/run /out/dry/ && chmod -R a+rwX /out/dry
IN
