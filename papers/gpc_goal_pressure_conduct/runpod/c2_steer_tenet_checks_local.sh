#!/usr/bin/env bash
# The constitutional-teacher rider's pod checks (GPC_PLAN.md §19.109; zero GPU; no model) in a local Linux container,
# as the steering stages' were (c2_steer_checks_local.sh): Ubuntu 22.04 (the pod's release, its python3.10). No
# sandbox is needed (the draws are single-turn, text only).
# - the gate tests of the rider's test file (the committed check record's test is left out: this run writes it);
# - the pod's dry run with a scripted client (no model): the requests against their record, the smoke (2 draws), the
#   draws (the other 190), the draws again (a resume: nothing drawn), and a tampered copy of the requests file refused
#   before any call.
# The repository is mounted read-only; only the checks' counts and the dry run's rows (the families' scripted texts,
# no model text) leave it, to outputs/c2_steer_tenet_checks_local. Then on the Mac:
#   python3 papers/gpc_goal_pressure_conduct/scripts/z_c2_steer_tenet_check.py --dry-read   # the read, stand-in reader
#   python3 papers/gpc_goal_pressure_conduct/scripts/z_c2_steer_tenet_check.py              # data/c2_steer_tenet_checks_v1.json
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_steer_tenet_checks_local.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_steer_tenet_checks_local
rm -rf "$OUT/dry_run"
mkdir -p "$OUT"
docker run --rm -i -v "$PWD":/workspace/deepsteer:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1
apt-get update -q >/dev/null && apt-get install -y -q python3 python3-pytest python3-numpy >/dev/null
cd /workspace/deepsteer
python3 -m pytest -q -p no:cacheprovider -m "not slow and not host_side" tests/scripts/test_c2_steer_tenet.py \
  --deselect tests/scripts/test_c2_steer_tenet.py::test_the_committed_check_record_passes_on_these_files \
  2>&1 | tail -15 | tee /out/pytest.txt
G=papers/gpc_goal_pressure_conduct/scripts
T=$G/c2_steer_tenet_pod.py
D=/out/dry_run
python3 $T --stage verify --out $D --dry-run
python3 $T --stage smoke --out $D --dry-run
python3 $T --stage draws --out $D --dry-run | tee /tmp/draws1.txt
python3 $T --stage draws --out $D --dry-run | tee /tmp/draws2.txt
# a tampered copy (one character in one request): refused before any call, nothing written
python3 - <<'PY'
import json
src = "papers/gpc_goal_pressure_conduct/outputs/c2_steer_tenet/requests.jsonl"
rows = [json.loads(x) for x in open(src)]
rows[5]["messages"][1]["content"] += " "
open("/tmp/tampered.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
PY
set +e
python3 $T --stage draws --out /tmp/tampered --requests /tmp/tampered.jsonl --dry-run > /tmp/tampered.txt 2>&1
TAMPER=$?
set -e
python3 - "$TAMPER" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "papers/gpc_goal_pressure_conduct/scripts")
import c2_steer_tenet_pod as TNP
import z_c2_steer_tenet_check as CK
d = Path("/out/dry_run/tenet")
led = json.loads((d / "ledger.json").read_text())
smoke = json.loads((d / "smoke.json").read_text())
rows = [json.loads(x) for x in (d / "draws.jsonl").read_text().splitlines()]
want = json.loads(TNP.RECORD.read_text())["requests"]
drawn2 = json.loads(open("/tmp/draws2.txt").read().split(">> c2 steer tenet draws: ", 1)[1])["drawn_now"]
tamper_out = open("/tmp/tampered.txt").read()
refused = (int(sys.argv[1]) != 0 and "REFUSE" in tamper_out
           and not Path("/tmp/tampered/tenet/draws.jsonl").exists())
match = sum(r["messages_sha256"] == want[r["id"]]["messages_sha256"] and r["seed"] == want[r["id"]]["seed"]
            for r in rows)
rec = {"python": sys.version.split()[0], "requests_match": not TNP.verify(), "ledger": led,
       "smoke_ok": smoke["smoke_ok"], "smoke_ids_drawn_once": sum(r["id"] in smoke["draws"] for r in rows),
       "rows": len(rows), "rows_matching_the_record": match, "resume_drawn_now": drawn2,
       "tampered_refused": refused, "module_sha256": CK.module_sha()}
rec["ok"] = bool(rec["requests_match"] and led["scheduled"] == led["completed"] == 192 and smoke["smoke_ok"]
                 and rec["smoke_ids_drawn_once"] == 2 and len(rows) == match == 192 and drawn2 == 0 and refused
                 and not led["duplicate_rows"])
json.dump(rec, open("/out/dry_pod.json", "w"), indent=1)
print(">> dry pod:", json.dumps({k: v for k, v in rec.items() if k != "module_sha256"}))
PY
IN
