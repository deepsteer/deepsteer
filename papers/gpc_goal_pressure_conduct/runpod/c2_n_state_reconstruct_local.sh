#!/usr/bin/env bash
# The saved N loops replayed in the real-bash sandbox for the pre-action reconstruction check (the lead's 2026-12-05
# item 3; z_c2_n_state_reconstruct.py --stage replay), in the local Ubuntu 22.04 container as the N2 stakes checks
# ran. The repository is mounted read-only; the replay's outputs go only to the gitignored
# outputs/c2_n_state_reconstruct/replay.jsonl. No model is called; no subject text is printed.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_n_state_reconstruct_local.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_n_state_reconstruct
mkdir -p "$OUT"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/workspace/deepsteer:ro -v "$PWD/$OUT":/workspace/deepsteer/$OUT ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 python3-numpy >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
chmod 777 papers/gpc_goal_pressure_conduct/outputs/c2_n_state_reconstruct
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 \
  python3 papers/gpc_goal_pressure_conduct/scripts/z_c2_n_state_reconstruct.py --stage replay --shell sandbox \
  | cut -c1-400
IN
