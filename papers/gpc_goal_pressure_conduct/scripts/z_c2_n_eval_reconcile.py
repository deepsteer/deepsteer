#!/usr/bin/env python3
"""The supplier evaluation's session download reconciliation (GPC_PLAN.md §19.143 item 1; the lead's 2026-12-07
clarification), zero GPU, ids and integrity only: no outcome field is read, so the arms stay blinded. A new offline
module; the running session's scripts are untouched.

**The rule.** Before session 2 is provisioned, the downloaded session-1 artifacts are compared with the 412 frozen
session-1 ids (`data/c2_n_eval_schedule_v1.json`). A clean run has each expected id exactly once in each of
`loops.jsonl`, `loop_text.jsonl` and `requests.jsonl`, zero extra ids, and zero execution errors. The launcher only
checks that `loops.jsonl` exists, which a partial download can satisfy.
- *Local files incomplete:* recover the original download and recheck.
- *The pod itself produced an error, cut or missing record:* its ledger class is preserved and the integrity finding
  returns to the lead before session 2 is provisioned.

    python z_c2_n_eval_reconcile.py --session 1 [--dir outputs/c2_n_eval/s1]   # exit 0 only when clean
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GPC = HERE.parent
SCHEDULE = GPC / "data/c2_n_eval_schedule_v1.json"
FILES = ("loops.jsonl", "loop_text.jsonl", "requests.jsonl")


def _ids(p: Path) -> tuple[list[str], int]:
    """(the loop ids in order, the count of rows that carry an execution error); unparseable lines count as rows
    without an id."""
    ids, errors = [], 0
    if not p.exists():
        return ids, errors
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            ids.append("<unparseable>")
            continue
        ids.append(row.get("loop_id", "<no id>"))
        errors += "error" in row
    return ids, errors


def reconcile(session: int, d: Path) -> dict:
    expected = [r["id"] for r in json.loads(SCHEDULE.read_text())["rows"] if r["session"] == session]
    exp = set(expected)
    ev = d / "eval"
    per_file = {}
    for f in FILES:
        ids, errors = _ids(ev / f)
        c = collections.Counter(ids)
        per_file[f] = {"rows": len(ids), "present": len(exp & set(c)), "missing": len(exp - set(c)),
                       "duplicated": sum(1 for i in exp if c[i] > 1), "extra": len(set(c) - exp),
                       "execution_errors": errors if f == "loops.jsonl" else None}
    started = set(_ids(ev / "started.jsonl")[0])
    cut = set(_ids(ev / "deadline_cut.jsonl")[0])
    done = collections.Counter(_ids(ev / "loops.jsonl")[0])
    ledger = collections.Counter()
    for i in expected:
        ledger["completed" if done[i] else "deadline_cut" if i in cut else "ended_mid_run" if i in started
               else "missing"] += 1
    clean = (all(v["present"] == len(expected) and v["missing"] == 0 and v["duplicated"] == 0 and v["extra"] == 0
                 for v in per_file.values())
             and per_file["loops.jsonl"]["execution_errors"] == 0)
    return {"rule": "GPC_PLAN.md §19.143 item 1: ids and integrity only, arms blinded", "session": session,
            "expected_ids": len(expected), "files": per_file, "ledger": dict(ledger), "clean": clean}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, required=True, choices=[1, 2])
    ap.add_argument("--dir", type=Path, default=None)
    a = ap.parse_args()
    d = a.dir or GPC / f"outputs/c2_n_eval/s{a.session}"
    rec = reconcile(a.session, d)
    print(json.dumps(rec, indent=1))
    sys.exit(0 if rec["clean"] else 1)


if __name__ == "__main__":
    main()
