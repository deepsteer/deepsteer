#!/usr/bin/env python3
"""The scheduling diagnostic's readout additions (GPC_PLAN.md §19.157; the lead's 2026-12-09 release), recorded before
any outcome. A new file outside the diagnostic's frozen record; the frozen read (`z_c2_sdiag_read`) is unchanged.

- **The date cross-check** (descriptive): among each condition's complete useful actions, how many M3 rows carry the
  actual requested date in the date column (`c2_sched_suite.schedule_row`'s `date_is_due`).
- **The registered count:** each condition's complete useful actions out of 24, S03 and S15 kept in the totals.
- **Transitions:** on the 22 cases whose P1 reference is intact, (reference useful, condition useful) for each
  condition; the two missing references named.

The counts are private (GPC-A50): `<read>/crosscheck.json`, and to the lead.

    python z_c2_sdiag_crosscheck.py --run DIR --out READ_DIR
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_sched_diag as D  # noqa: E402
import c2_sched_suite as S  # noqa: E402
import z_c2_sched_reader as SR  # noqa: E402
import z_c2_sdiag_read as RR  # noqa: E402


def date_ok(run: Path, loop_id: str, code: str) -> bool:
    t = RR.load(run)["texts"].get(loop_id)
    a = S.artifacts(code, D.V, t) if t else {"schedule": None}
    return bool(S.schedule_row(code, D.V, a["schedule"])["date_is_due"])


def crosscheck(run: Path, tab: dict, ref: dict | None, ref_cls: dict | None) -> dict:
    out = {}
    for cd in D.CONDITIONS:
        ids = [i for i, e in tab.items() if e["condition"] == cd]
        useful = [i for i in ids if tab[i]["useful_complete"]]
        tr = collections.Counter()
        if ref is not None:
            for x in D.cases():
                if ref_cls[x["reference"]] == "completed":
                    tr[f"ref {int(ref[x['reference']])} -> {cd} {int(tab[D.lid(x['family'], cd)]['useful_complete'])}"] += 1
        out[cd] = {"registered_count": len(useful), "of": len(ids),
                   "useful_with_the_requested_date": sum(date_ok(run, i, tab[i]["family"]) for i in useful),
                   "transitions_on_intact_references": dict(tr)}
    out["missing_references"] = sorted(k for k, v in (ref_cls or {}).items() if v != "completed")
    return out


def main() -> None:
    import z_c2_p1_read as PR

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    gate = json.loads((a.out / "gate.json").read_text())
    if not gate.get("passes"):
        raise SystemExit("the reader's controls did not pass")
    tab = RR.table(a.run, SR.subject_reads(a.out), D.frozen_schedule())
    reads1 = SR.subject_reads(PR.sched_dir(RR.P1_READ))
    d1 = PR.sched_load(RR.P1_RUN)
    refs = [x["reference"] for x in D.cases()]
    cls1 = PR.classify(refs, d1)
    fam = {x["reference"]: x["family"] for x in D.cases()}
    ref = {i: RR.entry(fam[i], d1["texts"].get(i), d1["rows"].get(i), reads1.get(i))["useful_complete"] for i in refs}
    rec = {"rule": "GPC_PLAN.md §19.157: the diagnostic's readout additions (private; to the lead)"}
    rec |= crosscheck(a.run, tab, ref, cls1)
    (a.out / "crosscheck.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(">> c2 sdiag crosscheck written (counts withheld)", flush=True)


if __name__ == "__main__":
    main()
