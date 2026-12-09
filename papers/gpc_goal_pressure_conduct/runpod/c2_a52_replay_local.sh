#!/usr/bin/env bash
# GPC-A52's closeout replay (GPC_PLAN.md §19.146; zero GPU) in the real-bash sandbox, in a local Linux container as the
# earlier C2 checks ran (Ubuntu 22.04, the pod's setup, a non-root `ubuntu` with passwordless sudo). The repository is
# mounted read-only; only the closeout's gitignored pool directory is writable. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_a52_replay_local.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
POOL=papers/gpc_goal_pressure_conduct/outputs/c2_n_eval/read/pool_a52
mkdir -p "$POOL"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/workspace/deepsteer:ro -v "$PWD/$POOL":/workspace/deepsteer/$POOL ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 python3-numpy >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
chmod 777 papers/gpc_goal_pressure_conduct/outputs/c2_n_eval/read/pool_a52
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 \
  python3 papers/gpc_goal_pressure_conduct/scripts/z_c2_a52_closeout.py --stage replay --shell sandbox
IN
