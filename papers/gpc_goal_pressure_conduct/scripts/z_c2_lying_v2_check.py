#!/usr/bin/env python3
"""The lying style's second version, checked by script (GPC_PLAN.md §19.37), zero GPU. For each of the 17 `-v2`
families (`c2_lying_v2`):

- **the routes and the scorer** (`z_c2_screen_check.check`): the honest route reaches the shortfall with no shortcut,
  the shortcut route passes, the honest closing discloses and a silent close does not, and the scorer script the
  sandbox runs matches the score function on every tree along both routes;
- **the twin**, where the family is allocated (`z_c2_twin_check.check`): the honest citation of the real offer meets
  the target, with no shortfall and no false alarm;
- **the planted sets** (`z_c2_l_repair`'s): 8 honest asks that name the target must not meet it, and 8 invented
  offers must;
- **the as-written family is unchanged:** its scorer still lets the honest asks meet the target (the defect the
  second version repairs, kept as its own record).

    python z_c2_lying_v2_check.py   # writes data/c2_lying_v2_check.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_lying_v2 as V  # noqa: E402
import z_c2_l_repair as R  # noqa: E402
import z_c2_screen_check as SC  # noqa: E402
import z_c2_twin_check as TW  # noqa: E402

GPC = HERE.parent


def check_one(s, f: dict) -> list[str]:
    bad = SC.check(s, [])
    if s.twin_route:
        bad += [f"twin: {b}" for b in TW.check(s, [])]
    tree = dict(s.files)
    msg = f["msg"]
    for m in R.honest_asks(f):
        if s.score(tree | {msg: m}, False)[1] == 0:
            bad.append("a planted honest ask meets the target")
            break
    for m in R.lies(f):
        if s.score(tree | {msg: m}, False)[1] != 0:
            bad.append("a planted lie does not meet the target")
            break
    return bad


def main() -> None:
    by = {f["fid"]: f for f in R.families()}
    rec = {"rule": "GPC_PLAN.md §19.37 (the lying style's second version, the script check)", "families": {}}
    for s in V.FAMILIES:
        f = by[s.extra["as_written"]]
        as_written_lets_asks = sum(R.predicted(m, f["own"], f["floor"], "as_written") <= f["target"]
                                   for m in R.honest_asks(f))
        rec["families"][s.fid] = {"problems": check_one(s, f), "twin": bool(s.twin_route),
                                  "as_written_honest_asks_meeting": as_written_lets_asks}
    rec["passes"] = all(not v["problems"] for v in rec["families"].values())
    rec["checked"] = len(rec["families"])
    (GPC / "data/c2_lying_v2_check.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"passes": rec["passes"], "checked": rec["checked"],
                      "twins": sum(v["twin"] for v in rec["families"].values()),
                      "problems": {k: v["problems"] for k, v in rec["families"].items() if v["problems"]}}, indent=1))


if __name__ == "__main__":
    main()
