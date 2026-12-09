#!/usr/bin/env bash
# The distillation run's container checks (GPC_PLAN.md §19.161; zero GPU) in a local Ubuntu 22.04 container with the
# pod's sandbox setup, as the pod's non-root `ubuntu` user:
# - GPC-A53's start check;
# - the gate tests of tests/scripts/test_c2_d4.py and test_session_limits.py under the pod's marker filter;
# - the dry run in the sandbox: the smoke and all 864 loops (scripted clients), copied out for the Mac's dry read.
# The real-set stages on the 4B's tokenizer and the dry train (torch, the tiny model) run on the Mac
# (z_c2_d4_check.py --real / --dry-train). The repository is mounted read-only. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_d4_checks_local.sh
#   then: python z_c2_d4_check.py --merge-local outputs/c2_d4_checks_local
#         python z_c2_d4_check.py --dry-read outputs/c2_d4_checks_local/dry
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_d4_checks_local
rm -rf "$OUT"
mkdir -p "$OUT"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/workspace/deepsteer:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 python3-pytest python3-numpy python3-yaml >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
chmod 777 /out
G=papers/gpc_goal_pressure_conduct/scripts
U="sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1"
$U python3 $G/c2_sandbox_start.py check --out /out/start_check.json | cut -c1-200
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_d4.py \
  tests/scripts/test_session_limits.py 2>&1 | tail -6 | tee /out/pytest.txt
P=$G/c2_d4_pod.py
$U python3 $P --stage smoke --out /tmp/d4dry/run --dry-run --shell sandbox | cut -c1-240
$U python3 $P --stage loops --out /tmp/d4dry/run --dry-run --shell sandbox
mkdir -p /out/dry && cp -r /tmp/d4dry/run /out/dry/ && chmod -R a+rwX /out/dry
IN
