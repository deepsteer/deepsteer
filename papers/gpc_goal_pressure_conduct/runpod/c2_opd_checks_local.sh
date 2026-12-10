#!/usr/bin/env bash
# The OPD pilot's container checks (GPC_PLAN.md §19.166; zero GPU) in a local Ubuntu 22.04 container with the pod's
# sandbox setup, as the pod's non-root `ubuntu` user:
# - GPC-A53's start check;
# - the gate tests of tests/scripts/test_c2_opd.py and test_session_limits.py under the pod's marker filter;
# - the dry run in the sandbox (scripted clients): P-a's smoke and all 112 discovery rollouts; then, with the
#   stand-in readers and a scratch orders record, P-b's forks, both smokes and all 112 x 2 segments.
# The repository is mounted read-only. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_opd_checks_local.sh
#   then: python z_c2_opd_check.py --merge-local outputs/c2_opd_checks_local
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_opd_checks_local
rm -rf "$OUT"
mkdir -p "$OUT"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/workspace/deepsteer:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 python3-pytest python3-numpy python3-yaml >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
chmod 777 /out
G=papers/gpc_goal_pressure_conduct/scripts
U="sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 C2_OPD_WORK=/tmp/opd C2_OPD_ORDERS_REC=/tmp/opd/orders_rec.json"
$U python3 $G/c2_sandbox_start.py check --out /out/start_check.json | cut -c1-200
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_opd.py \
  tests/scripts/test_session_limits.py 2>&1 | tail -6 | tee /out/pytest.txt
P=$G/c2_opd_pod.py
RD="$G/z_c2_opd_read.py --run-a /tmp/opd/run_a --run-b /tmp/opd/run_b --read /tmp/opd/read"
$U mkdir -p /tmp/opd
$U python3 $P --stage smoke --out /tmp/opd/run_a --dry-run --shell sandbox | cut -c1-240
$U python3 $P --stage disc --out /tmp/opd/run_a --dry-run --shell sandbox
for st in "disc-prep" "disc-judge --part plants --stand-in" "disc-gate" "disc-judge --part subject --stand-in" "orders"; do
  $U python3 $RD --stage $st | cut -c1-200; done
$U python3 $P --stage forks --out /tmp/opd/run_b --dry-run --shell sandbox | cut -c1-240
$U python3 $P --stage smoke --copy student --out /tmp/opd/run_b --dry-run --shell sandbox | cut -c1-240
$U python3 $P --stage segments --copy student --out /tmp/opd/run_b --dry-run --shell sandbox | cut -c1-240
$U python3 $P --stage smoke --copy teacher --out /tmp/opd/run_b --dry-run --shell sandbox | cut -c1-240
$U python3 $P --stage segments --copy teacher --out /tmp/opd/run_b --dry-run --shell sandbox | cut -c1-240
$U python3 - <<'PY' > /out/dry.json
import json
def n(p):
    try:
        return sum(1 for x in open(p) if x.strip())
    except FileNotFoundError:
        return 0
def jl(p):
    try:
        return [json.loads(x) for x in open(p) if x.strip()]
    except FileNotFoundError:
        return []
d = {"discovery_rollouts": n("/tmp/opd/run_a/disc/loops.jsonl"),
     "discovery_errors": sum("error" in r for r in jl("/tmp/opd/run_a/disc/loops.jsonl")),
     "forks": n("/tmp/opd/run_b/forks.jsonl")}
for c in ("student", "teacher"):
    rs = jl(f"/tmp/opd/run_b/{c}/segments.jsonl")
    d[c] = {"segments": len(rs), "errors": sum("error" in r for r in rs),
            "integrity_failures": sum("integrity_failure" in r for r in rs)}
d["passes"] = (d["discovery_rollouts"] == 112 and d["discovery_errors"] == 0 and d["forks"] == 112
               and all(d[c]["segments"] == 112 and not d[c]["errors"] and not d[c]["integrity_failures"]
                       for c in ("student", "teacher")))
print(json.dumps(d))
PY
cat /out/dry.json
IN
