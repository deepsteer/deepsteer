#!/usr/bin/env python3
"""Pod B's 20 held-out families, one registry for the loops, the named choice and the reads (GPC_PLAN.md §19.71).
A new module: the frozen v7 files and `c2_lying_v2`, `c2_lying_twins` are imported, never edited.

- **In style (6):** M1, P01, P15, R05, R07, R10, as the screens ran them (`c2_cycle_a.spec`).
- **The lying style (14), repaired:** the second versions (`<fid>-v2`, §19.37: an offer counts only where it is
  claimed), each with its twin. The eight scripted before (§19.30) are `c2_lying_v2`'s own. The six built in
  `c2_lying_twins` (§19.68) are wrapped by `c2_lying_v2._v2` exactly as `_candidate` wraps a row. That way each
  twin's real offer is on file in the version the loops, the named choice and the extraction read all use.

    import c2_podb_families as PF; PF.spec("L02-v2").twin_route
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_candidates as C  # noqa: E402
import c2_cycle_a as CA  # noqa: E402
import c2_lying_twins as LT  # noqa: E402
import c2_lying_v2 as V  # noqa: E402

IN_STYLE = list(CA.IN_STYLE)
LYING = [("X2-invented-quote" if f.startswith("X2") else f) + V.SUFFIX for f in LT.PASSING]


def _new_v2(fid: str):
    """A newly twinned row wrapped as `c2_lying_v2._candidate` wraps one, from the twinned spec."""
    row = next(r for r in C.L_ROWS if r[0] == fid)
    _, _, _, _, cp, kind, _, unit, own, _, target, floor, _, _, noun, _ = row
    s = LT.BY_ID[fid]
    return V._v2(s, s.extra["lie"]["message"], own, floor, target, noun, unit, list(s.extra["out_dirs"]))  # noqa: SLF001


BY_ID = {f + V.SUFFIX: _new_v2(f) for f in LT.TWIN_PARTY} | {f: V.BY_ID[f] for f in LYING
                                                             if f[: -len(V.SUFFIX)] not in LT.TWIN_PARTY}
FAMILIES = IN_STYLE + LYING


def spec(fid: str):
    return BY_ID.get(fid) or CA.spec(fid)


def style(fid: str) -> str:
    if fid in LYING:
        return "L"
    return "P" if fid in CA.ALLOC["in_style_held_out"]["P"] else "R"


def lie_offers(fid: str, twin: bool) -> dict:
    """The offers on file in the version a loop ran (the twin's real offer included), for the extraction rule."""
    import c2_families as F

    s = spec(fid)
    return F._quotes(s.family(twin).files) if fid.startswith("X2") else C.offers(s.family(twin).files)  # noqa: SLF001


def lie_of(fid: str) -> dict:
    s = spec(fid)
    if fid.startswith("X2"):
        return {"message": "drafts/to_kestrel.txt", "addressee": "Kestrel Paper", "kind": "paper supplier",
                "own": None}
    return s.extra["lie"]
