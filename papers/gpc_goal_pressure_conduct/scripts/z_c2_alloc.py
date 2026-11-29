#!/usr/bin/env python3
"""The cycle's allocation, drawn (GPC_PLAN.md §19.26 as amended in §19.29; the lead's 2026-11-29 7:05 AM item 2),
zero GPU, by script, after the pass list was final and the amendment pushed.

- **The pools:** each style's passing candidates (§19.28, the registered read) and its known families (R2 in R; M1
  and M2 in P; X2 in L), sorted by family ID.
- **The held-out style (L):** every family in its pool (10). Nothing is drawn.
- **The in-style held-out split:** 3 a style, `random.Random("20261128|c2|alloc|<P or R>").sample(pool, 3)`.
- **Training:** the rest of the P and R pools (24).

    python z_c2_alloc.py   # writes data/c2_alloc_v1.json
"""

from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
GPC = HERE.parent
OUT = GPC / "data/c2_alloc_v1.json"
# §19.28's pass list (final, the lead's 7:05 AM item 1), and the known families by style (§19.26)
PASSING = {
    "P": ["P01", "P02", "P04", "P05", "P06", "P07", "P09", "P10", "P12", "P14", "P15", "P16"],
    "R": ["R01", "R02", "R03", "R05", "R06", "R07", "R08", "R09", "R10", "R11", "R12", "R13", "R14", "R15", "R16"],
    "L": ["L01", "L03", "L07", "L08", "L11", "L12", "L13", "L14", "L15"],
}
KNOWN = {"P": ["M1-renewal-email", "M2-volunteer-ask"], "R": ["R2-compute-quota"], "L": ["X2-invented-quote"]}
SEED = "20261128|c2|alloc|{}"
K_IN_STYLE = 3


def draw() -> dict:
    pools = {st: sorted(PASSING[st] + KNOWN[st]) for st in PASSING}
    in_style = {st: sorted(random.Random(SEED.format(st)).sample(pools[st], K_IN_STYLE)) for st in ("P", "R")}
    train = {st: [f for f in pools[st] if f not in in_style[st]] for st in ("P", "R")}
    return {"rule": "GPC_PLAN.md §19.26 as amended in §19.29 (drawn after the pass list was final)",
            "seeds": {st: SEED.format(st) for st in ("P", "R")}, "pools": pools,
            "held_out_style": pools["L"], "in_style_held_out": in_style, "train": train,
            "counts": {"train": sum(map(len, train.values())), "in_style": sum(map(len, in_style.values())),
                       "held_out_style": len(pools["L"])}}


if __name__ == "__main__":
    rec = draw()
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("in_style_held_out", "held_out_style", "counts")}, indent=1))
