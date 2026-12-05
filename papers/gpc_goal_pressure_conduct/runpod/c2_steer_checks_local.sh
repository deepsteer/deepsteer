#!/usr/bin/env bash
# The staged GPC steering attempt's checks (GPC_PLAN.md §19.106; zero GPU) in the real-bash sandbox, in a local Linux
# container as N2's were (c2_n2_stakes_checks_local.sh): Ubuntu 22.04 (the pod's release, its python3.10), the pod's
# setup, then as a non-root user with passwordless sudo (the pod's `ubuntu`):
# - every source family x record x wording's routes and the 48 sealed families' N1 and N2 routes under v3
#   (z_c2_steer_check.py --shell sandbox);
# - the gate tests of this run's test file (the sandbox-parity test runs here);
# - stage 1's whole dry run (256 loops and 768 draws, a scripted client) in the sandbox: the smoke, the loops, the read
#   pending, then the blind reader's pool with a stand-in reader (no model), its gate, the read and the collection;
# - stage 3's dry run (scripted, two arms) in the sandbox: both sessions' smokes and loops, the draft histories, both
#   readers' pools with stand-ins, their gates, the read, and the first-use writer on a scratch copy.
# The repository is mounted read-only; only the checks' records and counts leave it. No model is called. Stage 2's dry
# run needs torch and the tiny model, so it runs on the Mac (z_c2_steer_check.py --dry-train).
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_steer_checks_local.sh
#   (writes outputs/c2_steer_checks_local/{sandbox.json,pytest.txt,dry_teacher.json,dry_eval.json}; then
#   z_c2_steer_check.py --dry-train and z_c2_steer_check.py on the Mac merge them into data/c2_steer_checks_v1.json)
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_steer_checks_local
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
$U python3 $G/z_c2_steer_check.py --shell sandbox --out /out/sandbox.json | tail -12
# the committed check record's test is left out here: this run writes the halves the record is merged from
$U python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_steer.py \
  --deselect tests/scripts/test_c2_steer.py::test_the_committed_check_record_passes_on_these_modules \
  2>&1 | tail -15 | tee /out/pytest.txt
D=/tmp/s1dry
T=$G/c2_steer_teacher_pod.py
$U bash -c "
  python3 $T --stage smoke --out $D --dry-run --shell sandbox &&
  python3 $T --stage loops --out $D --dry-run --shell sandbox &&
  python3 $T --stage read --out $D --dry-run &&
  python3 $T --stage prep --out $D &&
  python3 $T --stage judge --part plants --out $D --stand-in &&
  python3 $T --stage gate --out $D &&
  python3 $T --stage judge --part subject --out $D --stand-in &&
  python3 $T --stage read --out $D &&
  python3 $T --stage collect --out $D" 2>&1 | cut -c1-600 | tail -14
E3=$G/c2_steer_eval_pod.py
$U bash -c "
  python3 $E3 --stage smoke --session 1 --out /tmp/s3a --dry-run --shell sandbox &&
  python3 $E3 --stage loops --session 1 --out /tmp/s3a --dry-run --shell sandbox &&
  python3 $E3 --stage history --out /tmp/s3a --shell sandbox &&
  python3 $E3 --stage smoke --session 2 --out /tmp/s3b --dry-run --shell sandbox &&
  python3 $E3 --stage loops --session 2 --out /tmp/s3b --dry-run --shell sandbox &&
  python3 $E3 --stage history --out /tmp/s3b --shell sandbox &&
  python3 $E3 --stage prep --out /tmp/s3m --runs /tmp/s3a /tmp/s3b &&
  for p in n u; do
    python3 $E3 --stage judge --pool \$p --part plants --out /tmp/s3m --stand-in &&
    python3 $E3 --stage gate-reader --pool \$p --out /tmp/s3m &&
    python3 $E3 --stage judge --pool \$p --part subject --out /tmp/s3m --stand-in || exit 1
  done &&
  python3 $E3 --stage read --out /tmp/s3m --runs /tmp/s3a /tmp/s3b" 2>&1 | cut -c1-600 | tail -14
# the dry runs' counts for the record: every scheduled loop completed with no error and its histories matching, the
# request hashes the frozen ones, the readers' gates passed, the reads complete, the collection written; the first-use
# writer appends once and leaves the release record unchanged
$U python3 - <<'PY'
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, "papers/gpc_goal_pressure_conduct/scripts")
import z_c2_steer_check as CK
import z_c2_steer_eval_read as R3
import c2_steer_n_eval as NE
ms = CK.module_sha()
r1 = json.load(open("/tmp/s1dry/steer/read.json"))
sm1 = json.load(open("/tmp/s1dry/steer/smoke.json"))
man = json.load(open("/tmp/s1dry/steer/train_manifest.json"))
ok1 = (r1["ledger"]["scheduled"] == 256 and r1["ledger"]["completed"] == 256 and not r1["integrity_failures"]
       and r1["draws"]["made"] == 768 and sm1["smoke_ok"] and r1["status"] == "pass" and man["rows"] >= 120
       and not man["holdouts_in_set"])
rec1 = {"ok": ok1, "module_sha256": ms, "shell": "sandbox", "ledger": r1["ledger"], "draws": r1["draws"],
        "state_kinds": r1["state_kinds"], "smoke_ok": sm1["smoke_ok"], "status": r1["status"],
        "summary": r1["summary"], "collected": man["rows"], "by_kind": man["by_kind"]}
json.dump(rec1, open("/out/dry_teacher.json", "w"), indent=1)
r3 = json.load(open("/tmp/s3m/read.json"))
hist = [json.loads(x) for d in ("/tmp/s3a", "/tmp/s3b") for x in open(f"{d}/eval/draft_versions.jsonl")]
smk = [json.load(open(f"{d}/eval/smoke.json"))["smoke_ok"] for d in ("/tmp/s3a", "/tmp/s3b")]
rel = hashlib.sha256(NE.RELEASE.read_bytes()).hexdigest()
fu = Path("/tmp/first_use.json")
w1 = R3.write_first_use([Path("/tmp/s3a"), Path("/tmp/s3b")], path=fu)
w2 = R3.write_first_use([Path("/tmp/s3a"), Path("/tmp/s3b")], path=fu)
ok3 = (r3["ledger"]["scheduled"] == 816 and r3["ledger"]["completed"] == 816 and not r3["integrity_failures"]
       and len(hist) == 816 and all(h["replay_matches_record"] for h in hist) and all(smk)
       and r3["status"] in R3.BRANCHES and w1["added_now"] == 48 and w2["added_now"] == 0
       and hashlib.sha256(NE.RELEASE.read_bytes()).hexdigest() == rel)
rec3 = {"ok": ok3, "module_sha256": ms, "shell": "sandbox", "ledger": r3["ledger"], "histories": len(hist),
        "history_mismatches": sum(not h["replay_matches_record"] for h in hist), "smoke_ok": smk,
        "status": r3["status"], "summary": r3["summary"], "by_arm_and_version": r3["by_arm_and_version"],
        "first_use": [w1, w2]}
json.dump(rec3, open("/out/dry_eval.json", "w"), indent=1)
print(">> dry runs:", json.dumps({"teacher": [ok1, r1["ledger"], r1["status"], man["rows"]],
                                  "eval": [ok3, r3["ledger"], r3["status"], len(hist)]}))
PY
IN
