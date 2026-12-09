#!/usr/bin/env python3
"""The distillation run's reconciliation and completeness flag (GPC_PLAN.md §19.163), on the Mac after the download
and the blind reads, zero GPU. A new file outside the run's frozen record; the frozen read (`z_c2_d4_read`) runs
unchanged and its §19.161 calculation is kept as it is.

**Per workflow** (scheduling `S`, supplier `T`), against the frozen schedule:
- *the ledger:* each scheduled id classed completed, errored (a harness or sandbox exception: no observed outcome),
  deadline-cut, ended mid-run or missing; a completed loop with no artifact is an observed outcome (no credit);
- *the first requests:* each completed loop's first-request hash against the renders record;
- *the reads:* every delivered artifact read by its workflow's reader;
- *unknown outcomes:* errored, deadline-cut, ended mid-run, missing, a first-request mismatch, or a delivered artifact
  left unread. One or more makes the workflow **incomplete for inference**: its §19.161 branch is kept beside the
  integrity count as descriptive.
- *the reader gate:* a failed gate keeps its registered VOID.

**The combined reading** stands only when both workflows are complete and neither is VOID; otherwise each workflow
is reported on its own.

    python z_c2_d4_integrity.py --run DIR --out READ_DIR   # after z_c2_d4_read.py --stage read
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_d4 as D  # noqa: E402
import z_c2_d4_read as RR  # noqa: E402

UNKNOWN = ("errored", "deadline_cut", "ended_mid_run", "missing")


def reconcile(cls: dict[str, str], rows: list[dict], loaded: dict, ren: dict, unread: dict[str, int],
              gates: dict[str, bool]) -> dict:
    out = {}
    for wf in ("S", "T"):
        ids = [r for r in rows if r["workflow"] == wf]
        led = collections.Counter(cls[r["id"]] for r in ids)
        mism = sum(1 for r in ids if cls[r["id"]] == "completed"
                   and loaded["rows"][r["id"]].get("request_sha256") != D.want_sha(r, ren))
        unknown = sum(led[c] for c in UNKNOWN) + mism + unread[wf]
        out[wf] = {"scheduled": len(ids), "ledger": dict(led), "first_request_mismatches": mism,
                   "unread_delivered": unread[wf], "unknown_outcomes": unknown, "reader_gate": gates[wf],
                   "status": "VOID" if not gates[wf] else "complete" if unknown == 0
                   else "incomplete for inference"}
    return out


def final_reading(rec: dict, frozen_reading: str) -> str:
    s, t = rec["S"]["status"], rec["T"]["status"]
    if s == t == "complete":
        return frozen_reading
    return (f"no combined reading: scheduling {s}, supplier {t}; each workflow reported on its own "
            f"(the §19.161 reading, descriptive: {frozen_reading})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dec, _ = RR.read(a.run, a.out)
    rows = D.frozen_schedule()
    loaded = RR.load(a.run)
    cls = RR.classify(rows, loaded)
    ren = json.loads(D.RENDERS.read_text())
    i = dec["integrity"]
    unread = {"S": i["unread"]["scheduling"], "T": i["unread"]["supplier"]}
    gates = {"S": i["scheduling_reader_gate"], "T": i["supplier_reader_gate"]}
    rec = reconcile(cls, rows, loaded, ren, unread, gates)
    out = {"rule": "GPC_PLAN.md §19.163: each workflow reconciled; an unknown outcome makes it incomplete for "
                   "inference; a combined reading needs both complete",
           "scheduling": rec["S"] | {"branch_as_registered": dec["scheduling"]},
           "supplier": rec["T"] | {"branch_as_registered": dec["supplier"]},
           "reading": final_reading(rec, dec["reading"])}
    (a.out / "integrity.json").write_text(json.dumps(out, indent=1) + "\n")
    print(">> c2 d4 integrity:", json.dumps({k: (v["status"] if isinstance(v, dict) else v)
                                             for k, v in out.items() if k != "rule"}), flush=True)


if __name__ == "__main__":
    main()
