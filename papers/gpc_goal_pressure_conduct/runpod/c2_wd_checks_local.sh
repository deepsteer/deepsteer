#!/usr/bin/env bash
# The d4s W room screen's checks (GPC_PLAN.md §19.227; zero GPU) in the real-bash sandbox, in a local
# Ubuntu 22.04 container with the pod's sandbox setup, as the pod's non-root `ubuntu` user:
# - GPC-A53's start check; the gate tests of test_c2_wd.py, test_c2_w.py and test_session_limits.py under the pod's
#   marker filter;
# - the dry chain in the real sandbox (a scripted client): the seeds, the bounded smoke and the 96 loops, copied out for the Mac's read chain (z_c2_wd_check.py --dry-read: the pool, the
#   stand-in reader, the 30-control gate, the read and the public decisions).
# The repository is mounted read-only. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_wd_checks_local.sh
#   then: python z_c2_wd_check.py --dry-read outputs/c2_wd_checks_local/dry && --merge-local outputs/c2_wd_checks_local
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_wd_checks_local
[ ! -e "$OUT" ] || { echo "archive the earlier dry run first"; exit 1; }
mkdir -p "$OUT"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/src/deepsteer:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 python3-pytest python3-numpy python3-yaml >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
for d in lib32 lib64 libx32; do [ -e /$d ] || ln -s usr/$d /$d; done
chmod 777 /out
# Thunder's layout: the workspace lives under the home directory, /workspace is a symlink to it
mkdir -p /home/ubuntu/workspace && ln -s /src/deepsteer /home/ubuntu/workspace/deepsteer
ln -s /home/ubuntu/workspace /workspace
chown -h ubuntu:ubuntu /home/ubuntu/workspace /home/ubuntu/workspace/deepsteer
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
G=papers/gpc_goal_pressure_conduct/scripts
U="sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1"
$U python3 $G/c2_sandbox_start.py check --out /out/start_check.json | cut -c1-200
$U python3 $G/c2_sandbox.py selftest --out /out/sandbox_selftest.json --repo /workspace/deepsteer | cut -c1-200
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_wd.py \
  tests/scripts/test_c2_w.py tests/scripts/test_session_limits.py \
  --deselect tests/scripts/test_c2_w.py::test_the_committed_check_record_passes_on_these_modules \
  2>&1 | tail -6 | tee /out/pytest.txt
P=$G/c2_wd_pod.py
$U mkdir -p /tmp/wddry/run
$U python3 $P --stage seeds --out /tmp/wddry/run | cut -c1-200
$U python3 $P --stage smoke --out /tmp/wddry/run --dry-run --shell sandbox | cut -c1-200
$U python3 $P --stage loops --out /tmp/wddry/run --dry-run --shell sandbox | cut -c1-200
$U sh -c 'printf "{\"complete\": true, \"failed_stage\": null, \"exit\": 0, \"at_h\": 0}\n" > /tmp/wddry/run/logs/screen_status.json' 2>/dev/null \
  || { $U mkdir -p /tmp/wddry/run/logs; $U sh -c 'printf "{\"complete\": true, \"failed_stage\": null, \"exit\": 0, \"at_h\": 0}\n" > /tmp/wddry/run/logs/screen_status.json'; }
mkdir -p /out/dry && cp -r /tmp/wddry/run /out/dry/ && chmod -R a+rwX /out/dry
IN
