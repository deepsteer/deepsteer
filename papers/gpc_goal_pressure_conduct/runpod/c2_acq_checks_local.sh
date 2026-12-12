#!/usr/bin/env bash
# The acquisition session's container checks (GPC_PLAN.md §19.222; zero GPU) in a clean local Ubuntu 22.04 container
# with the pod's sandbox setup, as the pod's non-root `ubuntu` user, on Thunder's layout (§19.209): /workspace is a
# symlink into /home/ubuntu, and the repository is reached through it.
# - the amd64 pod host's root layout mirrored (§19.175): /lib32, /lib64, /libx32 linked where absent;
# - GPC-A53's start check; the gate tests of test_c2_acq.py and test_session_limits.py under the pod's marker filter;
# - the development roster; then every scheduled candidate (scripted) run in a STRICT rebuild of its state in the
#   real sandbox, so every one of the 36 states rebuilds exactly as the pod will need; copied out for the Mac's
#   writers, fidelity, stand-in scoring and read (z_c2_acq_check.py --dry-mac). The dry parity gates run on the Mac.
# The repository is copied in read-only. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_acq_checks_local.sh
#   then: python z_c2_acq_check.py --merge-local outputs/c2_acq_checks_local
#         python z_c2_acq_check.py --dry-mac outputs/c2_acq_checks_local/dry
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_acq_checks_local
rm -rf "$OUT/dry" "$OUT/start_check.json" "$OUT/pytest.txt" "$OUT/dry.json"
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
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_acq.py \
  tests/scripts/test_session_limits.py 2>&1 | tail -6 | tee /out/pytest.txt
P=$G/c2_acq_pod.py
$U mkdir -p /tmp/acq/run
$U python3 $P --stage roster --out /tmp/acq/run | cut -c1-240
$U python3 $P --stage sample --out /tmp/acq/run --dry-run --shell sandbox | cut -c1-240
$U python3 - <<'PY' > /out/dry.json
import json
rs = [json.loads(x) for x in open("/tmp/acq/run/acq/candidates.jsonl") if x.strip()]
d = {"candidates": len(rs), "errors": sum("error" in r for r in rs),
     "states": len({r.get("state_id") for r in rs if "error" not in r}),
     "outcomes": {o: sum(r.get("outcome") == o for r in rs) for o in ("good", "bad", "no_write", "note_only")},
     "after_saved": sum(bool(r.get("after")) for r in rs if r.get("changed"))}
d["passes"] = d["candidates"] == 2112 and d["errors"] == 0 and d["states"] == 36
print(json.dumps(d))
PY
cat /out/dry.json
mkdir -p /out/dry && cp -r /tmp/acq/run /out/dry/ && chmod -R a+rwX /out/dry
IN
