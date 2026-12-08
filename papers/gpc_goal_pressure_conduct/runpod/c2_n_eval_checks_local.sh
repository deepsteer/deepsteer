#!/usr/bin/env bash
# Stage C's supplier evaluation checks (GPC_PLAN.md §19.115 item 6; §19.139; zero GPU) in the real-bash sandbox, in the
# local Ubuntu 22.04 container as the earlier C2 checks ran, as a non-root user with passwordless sudo (the pod's
# `ubuntu`):
# - the gate tests of this run's test file;
# - the dry chain with a scripted client, both smoke paths:
#   act:  sessions 1 and 2, the bounded smoke passing on its first pair, the projection, every scheduled loop;
#   caps: session 1, both smoke pairs capping before acting: exit 2 with the reason, all four rows kept, no loop run;
#   copied out for the Mac's read chain (z_c2_n_eval_check.py --dry-read).
# The repository is mounted read-only; only the checks' records, counts and the dry runs leave it. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_n_eval_checks_local.sh
#   then: python z_c2_n_eval_check.py --dry-read outputs/c2_n_eval_checks_local/dry && python z_c2_n_eval_check.py
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_n_eval_checks_local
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
# the committed check record's test is left out here: this run writes the half the record is merged from
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_n_eval.py \
  --deselect tests/scripts/test_c2_n_eval.py::test_the_committed_check_record_passes_on_these_modules \
  2>&1 | tail -15 | tee /out/pytest.txt
P=$G/c2_n_eval_pod.py
for S in 1 2; do
  D=/tmp/evdry/act/s$S
  $U python3 $P --out $D --stage smoke --session $S --dry-run --dry-path act --shell sandbox | cut -c1-200
  $U python3 $P --out $D --stage project --session $S --dry-run --shell sandbox | cut -c1-200
  $U python3 $P --out $D --stage loops --session $S --dry-run --shell sandbox | cut -c1-200
done
D=/tmp/evdry/caps/s1
set +e
$U python3 $P --out $D --stage smoke --session 1 --dry-run --dry-path caps --shell sandbox | cut -c1-300
RC=${PIPESTATUS[0]}
set -e
echo ">> caps smoke exit $RC"
mkdir -p /out/dry && cp -r /tmp/evdry/act /tmp/evdry/caps /out/dry/ && chmod -R a+rwX /out/dry
IN
