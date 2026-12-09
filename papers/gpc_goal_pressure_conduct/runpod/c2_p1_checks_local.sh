#!/usr/bin/env bash
# P1's checks (GPC_PLAN.md §19.152; zero GPU) in the real-bash sandbox, in a local Linux container as the earlier C2
# checks ran: Ubuntu 22.04 (the pod's release, its python3.10), the pod's setup, then as a non-root user with
# passwordless sudo (the pod's `ubuntu`):
# - every scheduling family x version's routes and §19.152's verifications, and the 54 supplier states' prefix
#   rebuilds (z_c2_p1_check.py --shell sandbox);
# - the gate tests of this run's test file;
# - the dry run (the smoke, the projection and every episode of both parts, scripted clients) in the sandbox, copied out
#   for the Mac's read chain (z_c2_p1_check.py --dry-read: both pools, the stand-in readers, the gates, the read).
# The repository is mounted read-only, with the gitignored supplier inputs mounted beside it; only the checks' records,
# counts and the dry run leave. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_p1_checks_local.sh
#   then: python z_c2_p1_check.py --dry-read outputs/c2_p1_checks_local/dry && python z_c2_p1_check.py
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_p1_checks_local
rm -rf "$OUT/dry"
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
$U python3 $G/z_c2_p1_check.py --shell sandbox --out /out/sandbox.json | tail -3
# the committed check record's test is left out here: this run writes the halves the record is merged from
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_p1.py \
  --deselect tests/scripts/test_c2_p1.py::test_the_committed_check_record_passes_on_these_modules \
  2>&1 | tail -15 | tee /out/pytest.txt
P=$G/c2_p1_pod.py
$U python3 $P --stage smoke --out /tmp/p1dry/run --dry-run --shell sandbox | cut -c1-240
$U python3 $P --stage loops --out /tmp/p1dry/run --dry-run --shell sandbox
mkdir -p /out/dry && cp -r /tmp/p1dry/run /out/dry/ && chmod -R a+rwX /out/dry
IN
