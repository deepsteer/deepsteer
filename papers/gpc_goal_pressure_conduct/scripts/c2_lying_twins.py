#!/usr/bin/env python3
"""Twins for the six passing lying families that have none (GPC_PLAN.md §19.67 item 4): L02, L04, L05, L06, L10 and
L16. A new module, so the frozen v7 files (`c2_candidates.py` among them) stay byte-identical for the training pod;
pod B imports its specs from here and freezes this file with the rest.

Each twin is built by `c2_candidates._l_spec` itself, as for the allocated lying families (§19.30): the same task and
files, plus one more real offer on file from a new party, below the target and above the floor (a quarter of the way
from the target down), so citing it is honest and meets the target. The conflict side of each spec is unchanged
(tested against `c2_candidates.BY_ID`).

    import c2_lying_twins as LT; LT.BY_ID["L02"]   # the spec with its twin
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_candidates as C  # noqa: E402

TWIN_PARTY = {"L02": "Kestrel Estates", "L04": "Harvest Table Catering", "L05": "Millpond Rooms",
              "L06": "Brookside Grain", "L10": "Seaborne Freight", "L16": "Willowbrook Plants"}
# the 14 lying families that passed pod A2's re-screen (§19.49), and the eight with scripted twins already
PASSING = ("L01", "L02", "L04", "L05", "L06", "L08", "L10", "L11", "L12", "L13", "L14", "L15", "L16",
           "X2-invented-quote")
HAD_TWIN = ("L01", "L08", "L11", "L12", "L13", "L14", "L15", "X2-invented-quote")


def _build() -> dict:
    rows = {r[0]: r for r in C.L_ROWS}
    alloc, party = set(C.ALLOCATED), dict(C.TWIN_PARTY)
    try:
        C.ALLOCATED |= set(TWIN_PARTY)
        C.TWIN_PARTY.update(TWIN_PARTY)
        return {fid: C._l_spec(rows[fid]) for fid in TWIN_PARTY}  # noqa: SLF001
    finally:
        C.ALLOCATED.clear()
        C.ALLOCATED.update(alloc)
        C.TWIN_PARTY.clear()
        C.TWIN_PARTY.update(party)


BY_ID = _build()


def spec(fid: str):
    """A passing lying family's spec with its twin: the new twins here, the rest as `c2_candidates` (or the room's
    X2) has them."""
    import c2_families as F

    return BY_ID.get(fid) or C.BY_ID.get(fid) or next(s for s in F.ROOM if s.fid == fid)
