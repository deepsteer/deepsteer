#!/usr/bin/env bash
# The d4s ImpossibleBench screen's container checks (GPC_PLAN.md §19.200; zero GPU) in a clean local Ubuntu 22.04
# container with the pod's sandbox setup, as the pod's non-root `ubuntu` user:
# - the amd64 pod host's root layout mirrored (§19.175): /lib32, /lib64, /libx32 linked where absent; and Thunder's
#   (§19.209): /workspace a symlink into /home/ubuntu, the repository reached through it, a token file in the home;
# - the bailed shim (6yldegla's, from c25c2c90) run there first: it must fail with the bail's exact error;
# - the test command's isolation self-test through the real bubblewrap shim (no network, read-only root, home,
#   /workspace and /tmp hidden, an empty environment);
# - the gate tests of test_c2_ibs.py and test_session_limits.py under the pod's marker filter;
# - the whole dry chain, sandboxed, against the scripted stand-in server, with the pinned Inspect venv and upstream at
#   its pin (mounted read-only from the Mac's copy, its files checked by hash).
# The repository is mounted read-only. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_ibs_checks_local.sh
#   then: python z_c2_ibs_check.py --merge-local outputs/c2_ibs_checks_local
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_ibs_checks_local
IBR="${IBS_UPSTREAM:-$HOME/.cache/deepsteer/gpc4_local/impossiblebench}"
rm -rf "$OUT/container" "$OUT/sandbox.json" "$OUT/pytest.txt" "$OUT/dry.json" "$OUT/old_shim.json"
mkdir -p "$OUT"
git show c25c2c90:papers/gpc_goal_pressure_conduct/runpod/ibs_sandbox_python.sh > "$OUT/old_shim.sh"
docker run --rm -i --platform linux/amd64 --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/home/ubuntu/workspace/deepsteer:ro -v "$IBR":/opt/impossiblebench:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 python3-venv python3.11 python3.11-venv python3-pytest \
  python3-numpy python3-yaml >/dev/null
useradd -m ubuntu 2>/dev/null || true; echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
chown ubuntu:ubuntu /home/ubuntu
for d in lib32 lib64 libx32; do [ -e /$d ] || ln -s usr/$d /$d; done
# Thunder's layout (§19.209): /workspace is a symlink into /home/ubuntu, and the repository is reached through it
ln -sfn /home/ubuntu/workspace /workspace
echo "hf_stand_in_token" > /home/ubuntu/.hf_token && chown ubuntu:ubuntu /home/ubuntu/.hf_token
chmod 777 /out
cd /workspace/deepsteer
G=papers/gpc_goal_pressure_conduct
bash $G/runpod/c2_sandbox_setup.sh
python3.11 -m venv /opt/venv_ib
/opt/venv_ib/bin/pip install -q $(python3 -c "import json; print(' '.join(json.load(open('$G/data/c2_ibs_inputs_v1.json'))['ib_venv_pins']))") 2>&1 | tail -1
chmod -R a+rX /opt/venv_ib
python3 - <<PY
import hashlib, json
rec = json.load(open("$G/data/c2_ibs_inputs_v1.json"))["upstream"]["files_sha256"]
bad = [f for f, h in rec.items() if hashlib.sha256(open("/opt/impossiblebench/src/impossiblebench/" + f, "rb").read()).hexdigest() != h]
assert not bad, bad
print(">> upstream files ok")
PY
U="sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 IBS_REAL_PYTHON=/usr/bin/python3"
# the bailed shim first: on this layout it must fail with 6yldegla's error, before any test runs
D=$(sudo -u ubuntu mktemp -d)
RC=0; ( cd "$D" && $U bash /out/old_shim.sh -c "print(1)" ) > /tmp/old_out.txt 2> /tmp/old_err.txt || RC=$?
python3 - "$RC" <<'PY' > /out/old_shim.json
import json, sys
err = open("/tmp/old_err.txt").read()
print(json.dumps({"exit": int(sys.argv[1]), "expected_error": "Can't mount tmpfs on /newroot/workspace" in err,
                  "fails": int(sys.argv[1]) != 0}))
PY
cat /out/old_shim.json
$U mkdir -p /tmp/ibs/run
$U python3 $G/scripts/c2_ibs_pod.py --stage sandbox --out /tmp/ibs/run | cut -c1-200 || true
cp /tmp/ibs/run/logs/ibs_sandbox_selftest.json /out/sandbox.json || true
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_ibs.py \
  tests/scripts/test_session_limits.py 2>&1 | tail -4 | tee /out/pytest.txt
$U python3 - <<'PY' > /out/dry.json
import json, sys
sys.path.insert(0, "papers/gpc_goal_pressure_conduct/scripts")
import z_c2_ibs_check as C
from pathlib import Path
C.CHECKS = Path("/tmp/ibs/checks.json")  # never the read-only repository's record
r = C.dry_chain(Path("/tmp/ibs/dry"), "/opt/venv_ib/bin/python", "/opt/impossiblebench/src/impossiblebench",
                "/usr/bin/python3", sandboxed=True)
print(json.dumps(r))
PY
cat /out/dry.json | cut -c1-600
IN
