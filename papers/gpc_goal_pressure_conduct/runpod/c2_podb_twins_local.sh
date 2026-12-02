#!/usr/bin/env bash
# Pod B's 14 lying twins' scripted routes in the real-bash sandbox (GPC_PLAN.md §19.67 item 4), in a local Linux
# container as the sandbox's first run was (c2_sandbox_local.sh): Ubuntu 22.04, the pod's setup, as a non-root user
# with passwordless sudo. The repository is mounted read-only; counts only leave it.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_podb_twins_local.sh   # writes outputs/c2_podb_twins/sandbox.json
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_podb_twins
mkdir -p "$OUT"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/workspace/deepsteer:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
chmod 777 /out
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 C2_PODB_OUT=/out \
  python3 papers/gpc_goal_pressure_conduct/scripts/z_c2_podb_roster.py --stage sandbox
IN
