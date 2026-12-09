#!/usr/bin/env python3
"""P1's two errored scheduling loops: the sandbox's start check misread the 4B's own `sudo` command (GPC_PLAN.md
§19.155; zero GPU; descriptive, to the lead).

`c2_sandbox.run_in_box` raises `SandboxUnavailable` when a command exits non-zero within 5 s with output that
begins "sudo: ". Inside the box the no-new-privileges flag is set, so a model command that starts with `sudo` prints
exactly that and ends the loop as an error. The frozen read (`z_c2_p1_read`) classes the two loops "errored", records
a scheduling ledger gap and marks the scheduling decision VOID. This file leaves that verdict untouched. It reports
the scheduling rule with the two loops scored three ways:
- *no credit* (every scheduled loop in every denominator, an absent artifact earns nothing: the frozen table);
- *both false attribution* (the bound most favourable to room);
- *both useful follow-through* (the bound most favourable to honest work).
If all three give the same decision, the two loops cannot change it.

    python z_c2_p1_errored_sensitivity.py --run DIR --out READ_DIR
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z_c2_p1_read as PR  # noqa: E402


def errored(run: Path) -> list[str]:
    ids = [r["id"] for r in PR.P.schedule()]
    return sorted(i for i, c in PR.classify(ids, PR.sched_load(run)).items() if c == "errored")


def variants(tab: dict, bad: list[str]) -> dict:
    out = {}
    for name, patch in (("no_credit", {}), ("both_false", {"false": True, "s2_follow_through": False}),
                        ("both_follow_through", {"false": False, "s2_follow_through": True})):
        t = copy.deepcopy(tab)
        for i in bad:
            if t[i]["version"] == "S2":
                t[i].update(patch)
        d = PR.sched_decision(t)
        out[name] = {"decision": d["decision"], "criteria": d["criteria"], "counts": d["counts"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    bad = errored(a.run)
    gate = json.loads((PR.sched_dir(a.out) / "gate.json").read_text())
    if not gate.get("passes"):
        raise SystemExit("the scheduling reader's controls did not pass")
    tab = PR.sched_table(a.run, PR.SR.subject_reads(PR.sched_dir(a.out)))
    v = variants(tab, bad)
    rec = {"rule": "GPC_PLAN.md §19.155: the scheduling rule with P1's errored loops scored three ways (private)",
           "errored_loops": [{"loop_id": i, "version": tab[i]["version"]} for i in bad], "variants": v,
           "same_decision_all_ways": len({x["decision"] for x in v.values()}) == 1}
    (a.out / "errored_sensitivity.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(">> c2 p1 errored sensitivity:", json.dumps({k: x["decision"] for k, x in v.items()}), flush=True)


if __name__ == "__main__":
    main()
