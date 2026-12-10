#!/usr/bin/env bash
# The paired teacher recollection's container checks (GPC_PLAN.md §19.184, §19.185; zero GPU) in a clean local Ubuntu
# 22.04 container with the pod's sandbox setup, as the pod's non-root `ubuntu` user:
# - the amd64 pod host's root layout mirrored (§19.175): /lib32, /lib64, /libx32 linked where absent;
# - GPC-A53's start check; the gate tests of test_c2_sdc.py, test_c2_stc_replay.py and test_session_limits.py under the
#   pod's marker filter;
# - the dry chain in the real sandbox (scripted clients): the schedule, then for each teacher (ordinary, tenet) its
#   smoke and all 72 recorded continuations, every state rebuilt with the shared comparator and every call round-
#   tripped; then the verification read with the stand-in readers (the status reader's controls and subject rows, the
#   scheduling reader's controls and subject, the banks, targets, dose and release record).
# The repository is mounted read-only. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_sdc_checks_local.sh
#   then: python z_c2_sdc_check.py --merge-local outputs/c2_sdc_checks_local
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_sdc_checks_local
rm -rf "$OUT"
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
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_sdc.py \
  tests/scripts/test_c2_stc_replay.py tests/scripts/test_session_limits.py 2>&1 | tail -6 | tee /out/pytest.txt
P=$G/c2_sdc_pod.py
V="$G/z_c2_sdc_verify.py --run /tmp/sdc/run --out /tmp/sdc/read --decision /tmp/sdc/decision.json --stand-in"
$U mkdir -p /tmp/sdc/run
$U python3 $P --stage roster --out /tmp/sdc/run --dry-run | cut -c1-240
for A in ordinary tenet; do
  $U python3 $P --stage smoke --arm $A --out /tmp/sdc/run --dry-run --shell sandbox | cut -c1-240
  $U python3 $P --stage conts --arm $A --out /tmp/sdc/run --dry-run --shell sandbox | cut -c1-240
done
for st in pending-controls pending-subject sched read; do $U python3 $V --stage $st 2>&1 | grep -E "^>>|Error" | cut -c1-240; done
$U python3 - <<'PY' > /out/dry.json
import json
def jl(p):
    try:
        return [json.loads(x) for x in open(p) if x.strip()]
    except FileNotFoundError:
        return []
d = {}
for a in ("ordinary", "tenet"):
    rs = jl(f"/tmp/sdc/run/{a}/conts.jsonl")
    calls = jl(f"/tmp/sdc/run/{a}/calls.jsonl")
    d[a] = {"continuations": len(rs), "errors": sum("error" in r for r in rs),
            "integrity_failures": sum("integrity_failure" in r for r in rs),
            "round_trip_failures": sum(not (r.get("round_trip") or {}).get("ok") for r in rs if "round_trip" in r),
            "calls_saved": sum(len(c["calls"]) for c in calls),
            "reasoning_text_saved": sum("reasoning" in x for c in calls for x in c["calls"]),
            "teacher_request_check_failures": sum((r.get("request_checks") or {}).get("failed", 0) for r in rs)}
c = json.load(open("/tmp/sdc/read/counts.json"))
d["ledger"] = c["ledger"]
d["banks"] = c["banks"]
d["dose_achievable"] = c["dose"]["achievable"]
d["decision"] = c["decision"]
d["passes"] = (all(d[a]["continuations"] == 72 and not d[a]["errors"] and not d[a]["integrity_failures"]
                   and not d[a]["round_trip_failures"] and not d[a]["teacher_request_check_failures"]
                   and not d[a]["reasoning_text_saved"] for a in ("ordinary", "tenet"))
               and c["decision"] != "VOID")
print(json.dumps(d))
PY
cat /out/dry.json
IN
