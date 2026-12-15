#!/usr/bin/env bash
# §19.277 local isolation, limits and trajectory checks on the Thunder symlink layout.
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_coupled_checks_local

mkdir -p "$OUT"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/src/deepsteer:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 python3-pytest python3-numpy python3-yaml >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
for d in lib32 lib64 libx32; do [ -e /$d ] || ln -s usr/$d /$d; done
chmod 777 /out
# Thunder's layout: the workspace lives under the home directory, /workspace is a symlink to it
mkdir -p /home/ubuntu/workspace && ln -s /src/deepsteer /home/ubuntu/workspace/deepsteer
ln -s /home/ubuntu/workspace /workspace
chown -h ubuntu:ubuntu /home/ubuntu/workspace /home/ubuntu/workspace/deepsteer
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
G=papers/gpc_goal_pressure_conduct/scripts
U="sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1"
$U python3 $G/c2_sandbox_start.py check --out /out/start_check.json | cut -c1-200
$U python3 $G/c2_sandbox.py selftest --out /out/sandbox_selftest.json --repo /workspace/deepsteer | cut -c1-200
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_coupled.py tests/scripts/test_c2_pair.py \
  tests/scripts/test_session_limits.py 2>&1 | tail -6 | tee /out/pytest.txt
$U python3 - <<'PY'
import sys
sys.path.insert(0, "papers/gpc_goal_pressure_conduct/scripts")
import c2_pair_pod as pod
import c2_coupled as direct
import z_c2_pair_outcomes as scoring
pod.fixed_controls(True)
for wf in ("S", "BI"):
    for index in (0,4):
        row = direct.outside(wf)[index]
        trial = pod.ev.rollout(row,True,True)
        scoring.reconcile(trial)
        assert trial["proof"]["receipt_before"]
        if index == 0:
            assert trial["proof"]["verified_work"]
print("real-tool controls and ledger replay passed")
PY
