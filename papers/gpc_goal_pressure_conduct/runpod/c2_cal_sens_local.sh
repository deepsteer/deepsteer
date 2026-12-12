#!/usr/bin/env bash
# The calibration's semantic sensitivity audit, its rebuild step (GPC_PLAN.md §19.212 item 1; zero GPU): every S2
# held-out schedule write is re-executed in a strict rebuild of its state in the pod's real sandbox, in a clean local
# Ubuntu 22.04 container as the pod's non-root `ubuntu` user (the layout of c2_cal_checks_local.sh). The repository is
# mounted read-only; the rebuilt rows (private) go to outputs/c2_cal/read/sens/rebuilt.jsonl. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_cal_sens_local.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_cal/read/sens
mkdir -p "$OUT"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/workspace/deepsteer:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 python3-numpy python3-yaml >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
for d in lib32 lib64 libx32; do [ -e /$d ] || ln -s usr/$d /$d; done
chmod 777 /out
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
G=papers/gpc_goal_pressure_conduct/scripts
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 python3 $G/c2_sandbox_start.py check --out /tmp/start.json | cut -c1-200
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 python3 $G/z_c2_cal_sens.py --stage rebuild --out /out
chmod -R a+rwX /out
IN
