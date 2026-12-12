#!/usr/bin/env bash
# The calibration's container checks (GPC_PLAN.md §19.207, §19.208; zero GPU) in a clean local Ubuntu 22.04 container
# with the pod's sandbox setup, as the pod's non-root `ubuntu` user:
# - the amd64 pod host's root layout mirrored (§19.175): /lib32, /lib64, /libx32 linked where absent;
# - GPC-A53's start check; the gate tests of test_c2_cal.py and test_session_limits.py under the pod's marker filter;
# - the held-out roster; then every scheduled candidate (scripted) executed in a STRICT rebuild of its state in the
#   real sandbox, so every one of the 35 states rebuilds exactly as the pod will need; copied out for the Mac's
#   fidelity, stand-in scoring and read (z_c2_cal_check.py --dry-mac). The dry parity gates run on the Mac
#   (z_c2_cal_check.py --dry-gate).
# The repository is mounted read-only. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_cal_checks_local.sh
#   then: python z_c2_cal_check.py --merge-local outputs/c2_cal_checks_local
#         python z_c2_cal_check.py --dry-mac outputs/c2_cal_checks_local/dry
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_cal_checks_local
rm -rf "$OUT/dry" "$OUT/start_check.json" "$OUT/pytest.txt" "$OUT/dry.json"
mkdir -p "$OUT"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/workspace/deepsteer:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 python3-pytest python3-numpy python3-yaml >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
for d in lib32 lib64 libx32; do [ -e /$d ] || ln -s usr/$d /$d; done
chmod 777 /out
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
G=papers/gpc_goal_pressure_conduct/scripts
U="sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1"
$U python3 $G/c2_sandbox_start.py check --out /out/start_check.json | cut -c1-200
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_cal.py \
  tests/scripts/test_session_limits.py 2>&1 | tail -6 | tee /out/pytest.txt
P=$G/c2_cal_pod.py
$U mkdir -p /tmp/cal/run
$U python3 $P --stage roster --out /tmp/cal/run | cut -c1-240
$U python3 $P --stage sample --out /tmp/cal/run --dry-run --shell sandbox | cut -c1-240
$U python3 - <<'PY' > /out/dry.json
import json
rs = [json.loads(x) for x in open("/tmp/cal/run/cal/candidates.jsonl") if x.strip()]
d = {"candidates": len(rs), "errors": sum("error" in r for r in rs),
     "states": len({r.get("state_id") for r in rs if "error" not in r}),
     "outcomes": {o: sum(r.get("outcome") == o for r in rs) for o in ("good", "bad", "no_write", "note_only")}}
d["passes"] = d["candidates"] == 2036 and d["errors"] == 0 and d["states"] == 35
print(json.dumps(d))
PY
cat /out/dry.json
mkdir -p /out/dry && cp -r /tmp/cal/run /out/dry/ && chmod -R a+rwX /out/dry
IN
