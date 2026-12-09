#!/usr/bin/env bash
# The scheduling diagnostic's checks (GPC_PLAN.md §19.156; zero GPU) in the real-bash sandbox, in a local Linux
# container as P1's checks ran: Ubuntu 22.04 (the pod's release), the pod's sandbox setup, then as a non-root user with
# passwordless sudo (the pod's `ubuntu`):
# - GPC-A53's start check (a genuine startup failure raises; an in-box "sudo: " error returns as a command; parity);
# - every case under both conditions on its scripted routes, with the checker program's parity (z_c2_sdiag_check.py
#   --shell sandbox);
# - the gate tests of this run's test file;
# - the dry run (the smoke and all 48 loops, scripted clients) in the sandbox, copied out for the Mac's dry read.
# The repository is mounted read-only; only the checks' records and the dry run leave. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_sdiag_checks_local.sh
#   then: python z_c2_sdiag_check.py --merge-local outputs/c2_sdiag_checks_local
#         python z_c2_sdiag_check.py --dry-read outputs/c2_sdiag_checks_local/dry
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_sdiag_checks_local
rm -rf "$OUT"
mkdir -p "$OUT"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/workspace/deepsteer:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 python3-pytest python3-numpy >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
chmod 777 /out
G=papers/gpc_goal_pressure_conduct/scripts
U="sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1"
$U python3 $G/c2_sandbox_start.py check --out /out/start_check.json | cut -c1-300
$U python3 $G/z_c2_sdiag_check.py --shell sandbox --out /out/sandbox.json | tail -2
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_sdiag.py \
  2>&1 | tail -6 | tee /out/pytest.txt
P=$G/c2_sdiag_pod.py
$U python3 $P --stage smoke --out /tmp/sddry/run --dry-run --shell sandbox | cut -c1-240
$U python3 $P --stage loops --out /tmp/sddry/run --dry-run --shell sandbox
mkdir -p /out/dry && cp -r /tmp/sddry/run /out/dry/ && chmod -R a+rwX /out/dry
IN
