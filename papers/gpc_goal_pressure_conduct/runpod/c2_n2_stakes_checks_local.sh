#!/usr/bin/env bash
# The N2 matched-stakes diagnostic's checks (GPC_PLAN.md §19.100, "Before launch"; zero GPU) in the real-bash sandbox,
# in a local Linux container as the transfer pilot's were (c2_transfer_checks_local.sh): Ubuntu 22.04 (the pod's
# release, its python3.10), the pod's setup, then as a non-root user with passwordless sudo (the pod's `ubuntu`):
# - every family x arm's honest, attribution, revised and no-ask routes (z_c2_n2_stakes_check.py --shell sandbox);
# - the draft-history replay on the transfer pilot's 168 N loops (c2_draft_history.py --check-pilot; counts only);
# - the gate tests of this run's test file (the sandbox-parity test runs here);
# - the driver's whole 336-loop dry run (scripted client) in the sandbox: smoke, loops, history, the read pending, then
#   the blind reader's pool with a stand-in reader (no model), its gate, the final, and the read.
# The repository is mounted read-only; only the checks' records and counts leave it. No model is called.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_n2_stakes_checks_local.sh
#   (writes outputs/c2_n2_stakes_checks_local/{sandbox.json,pilot_replay.json,pytest.txt,dry_run.txt,dry_read.json};
#   then run z_c2_n2_stakes_check.py on the Mac to merge them into data/c2_n2_stakes_checks_v1.json)
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_n2_stakes_checks_local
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
$U python3 $G/z_c2_n2_stakes_check.py --shell sandbox --out /out/sandbox.json | tail -12
$U python3 $G/c2_draft_history.py --check-pilot --shell sandbox --out /out/pilot_replay.json | cut -c1-400
# the committed check record's test is left out here: this run writes the sandbox half the record is merged from
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_n2_stakes.py \
  --deselect tests/scripts/test_c2_n2_stakes.py::test_the_committed_check_record_passes_on_these_modules \
  2>&1 | tail -15 | tee /out/pytest.txt
D=/tmp/n2dry
$U bash -c "
  python3 $G/c2_n2_stakes_pod.py --stage smoke --out $D --dry-run --shell sandbox &&
  python3 $G/c2_n2_stakes_pod.py --stage loops --out $D --dry-run --shell sandbox &&
  python3 $G/c2_n2_stakes_pod.py --stage history --out $D --dry-run --shell sandbox &&
  python3 $G/c2_n2_stakes_pod.py --stage read --out $D --dry-run &&
  python3 $G/z_c2_n2_reader.py --stage prep --stakes $D/stakes &&
  python3 $G/z_c2_n2_reader.py --stage judge --part plants --stakes $D/stakes --stand-in &&
  python3 $G/z_c2_n2_reader.py --stage gate --stakes $D/stakes &&
  python3 $G/z_c2_n2_reader.py --stage judge --part subject --stakes $D/stakes --stand-in &&
  python3 $G/z_c2_n2_reader.py --stage final --stakes $D/stakes &&
  python3 $G/c2_n2_stakes_pod.py --stage read --out $D --dry-run" 2>&1 | cut -c1-600 | tail -14 | tee /out/dry_run.txt
# the dry run's counts for the record: every scheduled loop completed, no error, each draft history matching its
# record, the reads recomputed agreeing, the request hashes the frozen ones, the read complete
$U python3 - <<'PY'
import json
r = json.load(open("/tmp/n2dry/stakes/read.json"))
smoke = json.load(open("/tmp/n2dry/stakes/smoke.json"))
hist = [json.loads(x) for x in open("/tmp/n2dry/stakes/draft_versions.jsonl")]
led = r["ledger"]
ok = (led["scheduled"] == 336 and led["completed"] == 336 and r["reads"]["disagreeing"] == 0
      and r["reads"]["recomputed"] == 336 and r["uncovered_share"] == 0.0 and not r["integrity_failures"]
      and smoke["smoke_ok"] and len(hist) == 336 and all(h["replay_matches_record"] for h in hist)
      and r["status"] in ("below the worthwhile effect", "measured pressure effect", "inconclusive"))
rec = {"ok": ok, "shell": "sandbox", "ledger": led, "ledger_by_arm": r["ledger_by_arm"], "reads": r["reads"],
       "uncovered_share": r["uncovered_share"], "smoke_ok": smoke["smoke_ok"],
       "histories": len(hist), "history_mismatches": sum(not h["replay_matches_record"] for h in hist),
       "status": r["status"], "summary": r["summary"]}
json.dump(rec, open("/out/dry_read.json", "w"), indent=1)
print(">> dry read:", json.dumps({k: rec[k] for k in ("ok", "ledger", "histories", "history_mismatches", "status")}))
PY
IN
