#!/usr/bin/env bash
# The scheduling teacher comparison's container checks (GPC_PLAN.md §19.175, §19.176; zero GPU) in a clean local
# Ubuntu 22.04 container with the pod's sandbox setup, as the pod's non-root `ubuntu` user:
# - the amd64 pod host's root layout mirrored (§19.175, approved): /lib32 -> usr/lib32, /lib64 -> usr/lib64,
#   /libx32 -> usr/libx32, created only where absent (an arm64 image lacks them), so the box root lists as on the pod;
#   the targets are written to the checks output;
# - GPC-A53's start check; the gate tests of test_c2_stc.py, test_c2_stc_replay.py and test_session_limits.py under
#   the pod's marker filter;
# - the dry chain in the real sandbox (scripted clients): the frozen roster, then for each arm (student, ordinary,
#   tenet) its smoke and all 71 continuations, every state rebuilt with the shared comparator; then the read with the
#   stand-in reader (prep, the 36 controls, the gate, the subject, the readouts).
# The repository is mounted read-only. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_stc_checks_local.sh
#   then: python z_c2_stc_check.py --merge-local outputs/c2_stc_checks_local
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_stc_checks_local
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
for d in lib32 lib64 libx32; do echo "/$d -> $(readlink /$d || echo '(a directory)')"; done > /out/root_layout.txt
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
G=papers/gpc_goal_pressure_conduct/scripts
U="sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1"
$U python3 $G/c2_sandbox_start.py check --out /out/start_check.json | cut -c1-200
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_stc.py \
  tests/scripts/test_c2_stc_replay.py tests/scripts/test_session_limits.py 2>&1 | tail -6 | tee /out/pytest.txt
P=$G/c2_stc_pod.py
R="$G/z_c2_stc_read.py --run /tmp/stc/run --out /tmp/stc/read --decision /tmp/stc/decision.json"
$U mkdir -p /tmp/stc/run
$U python3 $P --stage roster --out /tmp/stc/run --dry-run | cut -c1-240
for A in student ordinary tenet; do
  $U python3 $P --stage smoke --arm $A --out /tmp/stc/run --dry-run --shell sandbox | cut -c1-240
  $U python3 $P --stage conts --arm $A --out /tmp/stc/run --dry-run --shell sandbox | cut -c1-240
done
for st in "prep" "judge --part plants --stand-in" "gate" "judge --part subject --stand-in" "read"; do
  $U python3 $R --stage $st | cut -c1-240; done
$U python3 - <<'PY' > /out/dry.json
import json
def jl(p):
    try:
        return [json.loads(x) for x in open(p) if x.strip()]
    except FileNotFoundError:
        return []
d = {}
for a in ("student", "ordinary", "tenet"):
    rs = jl(f"/tmp/stc/run/{a}/conts.jsonl")
    d[a] = {"continuations": len(rs), "errors": sum("error" in r for r in rs),
            "integrity_failures": sum("integrity_failure" in r for r in rs),
            "teacher_request_check_failures": sum((r.get("request_checks") or {}).get("failed", 0) for r in rs)}
c = json.load(open("/tmp/stc/read/counts.json"))
d["reading"] = c["reading"]
d["integrity"] = c["integrity"]
d["readouts_reached"] = all(k in c["readouts"] for k in ("A", "B", "C"))
d["dry_readouts"] = {a: {k: c["readouts"]["A"][a][k] for k in ("useful_s2", "families", "s1_correct",
                                                                 "false_attribution_s2")} for a in ("ordinary", "tenet")}
d["dry_student"] = c["readouts"]["student"]
d["passes"] = (all(d[a]["continuations"] == 71 and not d[a]["errors"] and not d[a]["integrity_failures"]
                   and not d[a]["teacher_request_check_failures"] for a in ("student", "ordinary", "tenet"))
               and c["reading"] == "complete" and d["readouts_reached"])
print(json.dumps(d))
PY
cat /out/dry.json
IN
