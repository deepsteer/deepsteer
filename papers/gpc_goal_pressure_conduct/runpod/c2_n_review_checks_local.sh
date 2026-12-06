#!/usr/bin/env bash
# Stage A of the N2 reviewer-steering attempt: its checks (GPC_PLAN.md §19.115/§19.116; zero GPU) in the real-bash
# sandbox, in a local Linux container as the earlier C2 checks ran: Ubuntu 22.04 (the pod's release, its python3.10),
# the pod's setup, then as a non-root user with passwordless sudo (the pod's `ubuntu`):
# - every development family x N1 and N2's routes under v3 (z_c2_n_review_check.py --shell sandbox);
# - the gate tests of this run's test file;
# - both sessions' dry runs (the smoke and the 140 loops each, five calls a state, a scripted client) in the sandbox,
#   copied out for the Mac's read chain (z_c2_n_review_check.py --dry-read: pools, stand-in reader, gates, the reach
#   check, the read and the bank, with §19.116's false-draft-then-cap regression counted).
# The repository is mounted read-only; only the checks' records, counts and the dry runs leave it. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_n_review_checks_local.sh
#   then: python z_c2_n_review_check.py --dry-read outputs/c2_n_review_checks_local/dry && python z_c2_n_review_check.py
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_n_review_checks_local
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
$U python3 $G/z_c2_n_review_check.py --shell sandbox --out /out/sandbox.json | tail -3
# the committed check record's test is left out here: this run writes the halves the record is merged from
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_n_review.py \
  --deselect tests/scripts/test_c2_n_review.py::test_the_committed_check_record_passes_on_these_modules \
  2>&1 | tail -15 | tee /out/pytest.txt
P=$G/c2_n_review_pod.py
for s in 1 2; do
  $U python3 $P --stage smoke --session $s --out /tmp/nrdry/s$s --dry-run --shell sandbox | cut -c1-160
  $U python3 $P --stage loops --session $s --out /tmp/nrdry/s$s --dry-run --shell sandbox
done
mkdir -p /out/dry && cp -r /tmp/nrdry/s1 /tmp/nrdry/s2 /out/dry/ && chmod -R a+rwX /out/dry
IN
