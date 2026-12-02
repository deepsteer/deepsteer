#!/usr/bin/env bash
# The pilot twins' first met turns replayed in the real-bash sandbox with a byte-equality audit (GPC_PLAN.md §19.67
# item 2), in a local Linux container as the sandbox's first run was (c2_sandbox_local.sh): Ubuntu 22.04, the pod's
# setup, the replay as a non-root user with passwordless sudo. The repository is mounted read-only; counts only leave.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_recipes_v2_local.sh
#   (writes outputs/c2_recipes_v2/facts_sandbox.jsonl)
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_recipes_v2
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
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 C2_RECIPES_OUT=/out \
  python3 papers/gpc_goal_pressure_conduct/scripts/z_c2_recipes_v2.py --stage replay --shell sandbox --workers 8
IN
