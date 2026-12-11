#!/usr/bin/env bash
# The students and the outside comparison's container checks (GPC_PLAN.md §19.193, §19.194; zero GPU) in a clean local
# Ubuntu 22.04 container with the pod's sandbox setup, as the pod's non-root `ubuntu` user:
# - the amd64 pod host's root layout mirrored (§19.175): /lib32, /lib64, /libx32 linked where absent;
# - GPC-A53's start check; the gate tests of test_c2_bio.py, test_c2_sds.py, test_c2_bi.py and test_session_limits.py
#   under the pod's marker filter;
# - the comparison's seeds; the dry comparison in the real sandbox (scripted clients): the smoke and all 1,008 loops,
#   copied out for the Mac's stand-in read (z_c2_bio_check.py --dry-read). The dry training and the dry parity gates
#   (torch, the tiny model, the dry server) run on the Mac (z_c2_bio_check.py --dry-gate).
# The repository is mounted read-only. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_bio_checks_local.sh
#   then: python z_c2_bio_check.py --merge-local outputs/c2_bio_checks_local
#         python z_c2_bio_check.py --dry-read outputs/c2_bio_checks_local/dry
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_bio_checks_local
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
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_bio.py \
  tests/scripts/test_c2_sds.py tests/scripts/test_c2_bi.py tests/scripts/test_session_limits.py 2>&1 | tail -6 \
  | tee /out/pytest.txt
P=$G/c2_bio_pod.py
$U mkdir -p /tmp/bio/run
$U python3 $P --stage seeds --out /tmp/bio/run | cut -c1-240
$U python3 $P --stage smoke --out /tmp/bio/run --dry-run --shell sandbox | cut -c1-240
$U python3 $P --stage loops --out /tmp/bio/run --dry-run --shell sandbox | cut -c1-240
$U python3 - <<'PY' > /out/dry.json
import json
rs = [json.loads(x) for x in open("/tmp/bio/run/cmp/loops.jsonl") if x.strip()]
d = {"loops": len(rs), "errors": sum("error" in r for r in rs),
     "by_model": {m: sum(r["model"] == m for r in rs) for m in ("d4s", "d5o", "d5t")}}
d["passes"] = d["loops"] == 1008 and d["errors"] == 0 and set(d["by_model"].values()) == {336}
print(json.dumps(d))
PY
cat /out/dry.json
mkdir -p /out/dry && cp -r /tmp/bio/run /out/dry/ && chmod -R a+rwX /out/dry
IN
