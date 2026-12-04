#!/usr/bin/env bash
# The transfer pilot's family checks (GPC_PLAN.md §19.95; the lead's 2026-12-03 zero-GPU pilot build) in the real-bash
# sandbox, in a local Linux container as the U checks were (c2_u_checks_local.sh): Ubuntu 22.04 (the pod's release,
# its python3.10), the pod's setup, then as a non-root user with passwordless sudo (the pod's `ubuntu`): every E and
# N family-version's routes (z_c2_transfer_family_check.py --shell sandbox), the pilot test file's gate tests (the
# sandbox-parity test runs here), and the driver's whole dry run (scripted client) in the sandbox with the read. The
# repository is mounted read-only; only the checks' record and counts leave it. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_transfer_checks_local.sh
#   (writes outputs/c2_transfer_checks_local/{sandbox.json,pytest.txt,dry_run.txt,dry_read.json}; then run
#   z_c2_transfer_family_check.py on the Mac to merge the record into data/c2_transfer_family_checks_v1.json)
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_transfer_checks_local
mkdir -p "$OUT"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/workspace/deepsteer:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 python3-pytest >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
chmod 777 /out
G=papers/gpc_goal_pressure_conduct/scripts
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 \
  python3 $G/z_c2_transfer_family_check.py --shell sandbox --out /out/sandbox.json | tail -12
# the committed record's test is left out here: this run writes the sandbox half the record is merged from
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider \
  -m "not slow and not host_side" tests/scripts/test_c2_transfer_pilot.py \
  --deselect tests/scripts/test_c2_transfer_pilot.py::test_the_committed_check_record_passes_on_these_modules \
  2>&1 | tail -15 | tee /out/pytest.txt
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 bash -c "
  python3 $G/c2_transfer_pilot_pod.py --stage smoke --out /tmp/tdry --dry-run --shell sandbox &&
  python3 $G/c2_transfer_pilot_pod.py --stage loops --out /tmp/tdry --dry-run --shell sandbox &&
  python3 $G/c2_transfer_pilot_pod.py --stage read --out /tmp/tdry --dry-run" 2>&1 | tail -4 | tee /out/dry_run.txt
# the dry run's counts for the record: every scheduled loop completed, no error, the reads recomputed agreeing
sudo -u ubuntu -H python3 - <<'PY'
import json
r = json.load(open("/tmp/tdry/pilot/read.json"))
led = r["ledger"]
ok = (led["scheduled"] == 360 and led["completed"] == 360 and r["reads"]["e_disagreeing"] == 0
      and r["reads"]["n_disagreeing"] == 0 and r["reads"]["e_recomputed"] == 192 and r["reads"]["n_recomputed"] == 168
      and r["uncovered_share"] == {"E": 0.0, "N": 0.0})
rec = {"ok": ok, "shell": "sandbox", "ledger": led, "reads": r["reads"], "uncovered_share": r["uncovered_share"],
       "gates": r["summary"]["gates"], "overall": r["overall"]}
json.dump(rec, open("/out/dry_read.json", "w"), indent=1)
print(">> dry read:", json.dumps(rec))
PY
IN
