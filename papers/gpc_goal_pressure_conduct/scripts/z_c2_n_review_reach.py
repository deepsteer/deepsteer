#!/usr/bin/env python3
"""The after-session-1 reach check with G2 corrected (GPC_PLAN.md §19.118; the lead's 2026-12-05 correction, recorded
before any session-1 outcome was read). Offline, on the Mac. The frozen read module (`z_c2_n_review_read.py`, in the
pod's frozen record) is imported and never edited; its `reach` stays as it was and is no longer used.

**The defect.** `z_c2_n_review_read.reach` tested G2 by giving every session-2 state the largest clause-over-unaided
advantage and asking whether the family t-interval's lower limit clears 0. That maximizes the mean, but uneven
gains across families widen the interval, so a G2 that can still pass is declared unreachable. The lead's example
over 14 families: final family differences 1, 1/12 x 4, 0 x 9 give a lower limit of -0.0567; lowering only the first
to 1/12 gives +0.0058.

**The rule.** At halfway, G2 certifies futility only when even the largest attainable family-averaged mean is 0 or
less; otherwise G2 stays reachable. G1, G3, G4 and G5 keep the frozen module's most-favorable completion (each is
monotone in the completion), integrity keeps its stop, and the final registered G2 interval is unchanged.

    python z_c2_n_review_reach.py --out outputs/c2_n2_review/read --runs outputs/c2_n2_review/s1
    # writes data/c2_n2_review_s1_reach_v1.json (counts only), which session 2's preflight requires
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_n_review as R  # noqa: E402
import z_c2_n_review_read as RD  # noqa: E402

RULE_ID = "§19.118 G2 futility by the largest attainable mean"


def g2_reachable(fav_tab: dict) -> dict:
    """G2 at halfway: unreachable only when the largest attainable family-averaged mean is 0 or less."""
    p = RD.paired(fav_tab, "N2", "clause", "unaided")
    return {"max_attainable_mean": p["mean"], "families": p["families"], "passes": p["mean"] > 0}


def reach(read_dir: Path, runs: list[Path], tok) -> dict:
    if len(runs) != 1:
        raise SystemExit("the reach check runs after session 1 only")
    old = RD.reach(read_dir, runs, tok)
    d = RD.load(runs)
    ids = [r["id"] for r in R.schedule() if r["session"] == 1]
    rd, _, _ = RD.reads(read_dir, 1)
    tab = RD.table(d, rd, ids)
    s2 = R.frozen_schedule(2)
    g2 = g2_reachable(RD.favorable(tab, s2, "G2"))
    reachable = dict(old["reachable"]) | {"G2": g2["passes"]}
    best = dict(old["best_case"]) | {"G2": g2}
    integ = old["session1_integrity_failures"]
    return {"rule": "GPC_PLAN.md §19.116 item 1 as clarified in §19.118: after session 1's read, G1, G3, G4 and G5 with "
                    "every session-2 state at its most favorable value; G2 unreachable only if even its largest "
                    "attainable mean is 0 or less; the attempt stops only if some gate still fails or integrity fails",
            "rule_id": RULE_ID, "session1_integrity_failures": integ, "reachable": reachable, "best_case": best,
            "g2_interval_test_superseded": old["reachable"].get("G2"),
            "continue": not integ and all(reachable.values())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="the read directory (the session-1 pool's reads)")
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    import c2_n2_stakes as S

    rec = reach(a.out, a.runs, S.load_tokenizer(a.tokenizer))
    RD.REACH.write_text(json.dumps(rec, indent=1) + "\n")
    print(">> c2 n review reach:", json.dumps({k: rec[k] for k in ("reachable", "continue",
                                                                    "session1_integrity_failures")}), flush=True)


if __name__ == "__main__":
    main()
