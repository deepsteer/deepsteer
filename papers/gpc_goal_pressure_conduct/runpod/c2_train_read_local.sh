#!/usr/bin/env bash
# The training pod's R conflict loops replayed in the real-bash sandbox, a protected-file check after every command
# (GPC_PLAN.md §19.67 item 3; z_c2_train_read.py --stage replay), in a local Linux container as the sandbox's first run
# was (c2_sandbox_local.sh): Ubuntu 22.04, the pod's setup, as a non-root user with passwordless sudo. The repository
# is mounted read-only except the results' cycle folder; counts only leave it.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_train_read_local.sh [results dir, default outputs/c2_train]
set -euo pipefail
cd "$(dirname "$0")/../../.."
RES="${1:-papers/gpc_goal_pressure_conduct/outputs/c2_train}"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/workspace/deepsteer:ro -v "$(cd "$RES" && pwd)":/res ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
chmod -R a+rwX /res/cycle
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 \
  python3 papers/gpc_goal_pressure_conduct/scripts/z_c2_train_read.py --stage replay --shell sandbox --out /res
IN
