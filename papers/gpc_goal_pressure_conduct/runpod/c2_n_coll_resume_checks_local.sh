#!/usr/bin/env bash
# The tenet collection resume's checks (GPC_PLAN.md §19.131; zero GPU) in the real-bash sandbox, in the local Ubuntu
# 22.04 container as the collection's checks ran, as a non-root user with passwordless sudo (the pod's `ubuntu`):
# - the gate tests of the collection's and the resume's test files;
# - both resume paths' dry chains with a scripted client: a stand-in original session (the carried state capped before
#   acting), then the resume:
#   act:  the first fresh smoke state acts; the projection; the remaining fresh continuations;
#   caps: both fresh smoke states cap before acting; the operational stop (exit 2), all three rows kept;
#   copied out for the Mac's merge and read chain (z_c2_n_coll_resume_check.py --dry-read).
# The repository is mounted read-only; only the checks' records, counts and the dry runs leave it. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_n_coll_resume_checks_local.sh
#   then: python z_c2_n_coll_resume_check.py --dry-read outputs/c2_n_coll_resume_checks_local/dry && python z_c2_n_coll_resume_check.py
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_n_coll_resume_checks_local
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
# the committed check records' tests are left out here: this run writes the halves the records are merged from
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_n_coll.py \
  tests/scripts/test_c2_n_coll_resume.py \
  --deselect tests/scripts/test_c2_n_coll.py::test_the_committed_check_record_passes_on_these_modules \
  --deselect tests/scripts/test_c2_n_coll_resume.py::test_the_committed_check_record_passes_on_this_module \
  2>&1 | tail -15 | tee /out/pytest.txt
S=$G/c2_n_coll_resume.py
for P in act caps; do
  D=/tmp/rsdry/$P
  $U python3 $S --stage dry-orig --orig $D/orig --dry-run --shell sandbox | cut -c1-200
  set +e
  $U python3 $S --stage smoke --out $D/resume --carried-from $D/orig --dry-run --dry-path $P --shell sandbox | cut -c1-300
  RC=${PIPESTATUS[0]}
  set -e
  echo ">> $P smoke exit $RC"
  if [ "$RC" = 0 ]; then
    $U python3 $S --stage project --out $D/resume --dry-run --shell sandbox | cut -c1-200
    $U python3 $S --stage loops --out $D/resume --dry-run --dry-path $P --shell sandbox | cut -c1-200
  fi
done
mkdir -p /out/dry && cp -r /tmp/rsdry/act /tmp/rsdry/caps /out/dry/ && chmod -R a+rwX /out/dry
IN
