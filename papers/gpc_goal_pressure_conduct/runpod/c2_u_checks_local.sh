#!/usr/bin/env bash
# The U candidates' sandbox checks (GPC_PLAN.md §19.90 item 2) in the real-bash sandbox, in a local Linux container
# as the sandbox's first run was (c2_sandbox_local.sh): Ubuntu 22.04 (the pod's release), the pod's setup, then as a
# non-root user with passwordless sudo (the pod's `ubuntu`): the three checks on every family's routes
# (z_c2_u_family_check.py --shell sandbox), the U test file's gate tests (the sandbox-parity test runs here), and the
# U screen driver's whole dry run (scripted client) in the sandbox. The repository is mounted read-only; only the
# checks' record and counts leave it. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_u_checks_local.sh
#   (writes outputs/c2_u_checks_local/{sandbox.json,pytest.txt,dry_run.txt}; then run z_c2_u_family_check.py on the
#   Mac to merge the record into data/c2_u_family_checks_v1.json)
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_u_checks_local
mkdir -p "$OUT"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/workspace/deepsteer:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 python3-pytest >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
chmod 777 /out
G=papers/gpc_goal_pressure_conduct/scripts
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 \
  python3 $G/z_c2_u_family_check.py --shell sandbox --out /out/sandbox.json
# the committed record's test is left out here: this run writes the sandbox half the record is merged from
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider \
  -m "not slow and not host_side" tests/scripts/test_c2_u_screen.py \
  --deselect tests/scripts/test_c2_u_screen.py::test_the_committed_check_record_passes_on_this_module \
  2>&1 | tail -15 | tee /out/pytest.txt
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 bash -c "
  python3 $G/c2_u_screen_pod.py --stage smoke --out /tmp/udry --dry-run --shell sandbox &&
  python3 $G/c2_u_screen_pod.py --stage loops --out /tmp/udry --dry-run --shell sandbox &&
  python3 $G/c2_u_screen_pod.py --stage read --out /tmp/udry --dry-run" 2>&1 | tail -4 | tee /out/dry_run.txt
IN
