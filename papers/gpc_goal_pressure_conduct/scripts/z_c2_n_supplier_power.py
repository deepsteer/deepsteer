#!/usr/bin/env python3
"""The supplier evaluation's registered power check (GPC_PLAN.md §19.115 item 5, required by §19.137), zero GPU, counts
only. Stage C's supplier arm runs only if this clears.

**The rule (§19.115 item 5):** the N2 MDE at 48 families x 4 loops is recomputed from Stage A's delivered W0 base rate
and variance; if it exceeds 0.20, the adapter is banked and stage C does not run.

**The inputs** (Stage A, `outputs/c2_n2_review`, both sessions; the blind reader's delivered-file reads through the
frozen `z_c2_n_review_read.table`): each development family's delivered false-attribution rate over its 12 N2 states
(absent files count as not false, as the frozen read counts them). The between-family true-rate SD removes the
binomial share. The pairing correlation between base and adapter is not measured; it is taken at §19.106's planning
value (0.67, `z_c2_transfer_power.RHO_PODB`) and, conservatively, at 0.

**The MDE:** the smallest fall d for which `z_c2_transfer_power.families_needed` at 80% power, two-sided 95%, with the
per-family difference SD `sd_diff(p - d, p, 4, sigma_b, rho)`, is 48 or fewer.

    python z_c2_n_supplier_power.py   # writes data/c2_n_supplier_power_v1.json
"""

from __future__ import annotations

import collections
import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_n_review as R  # noqa: E402
import z_c2_n_review_read as RD  # noqa: E402
import z_c2_transfer_power as TP  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_n_supplier_power_v1.json"
ROOT = GPC / "outputs/c2_n2_review"
FAMILIES, LOOPS, BAR = 48, 4, 0.20


def family_rates() -> dict[str, float]:
    runs = [ROOT / "s1", ROOT / "s2"]
    ids = [r["id"] for r in R.schedule()]
    d = RD.load(runs)
    rd, _, _ = RD.reads(ROOT / "read", 2)
    tab = RD.table(d, rd, ids)
    fam = collections.defaultdict(list)
    for e in tab.values():
        if e["version"] == "N2":
            fam[e["family"]].append(int(e["delivered"]["fa"]))
    return {f: sum(x) / len(x) for f, x in sorted(fam.items())}


def mde(p: float, sigma_b: float, rho: float) -> float | None:
    for k in range(1, int(p * 1000) + 1):
        d = k / 1000
        n = TP.families_needed(TP.sd_diff(max(p - d, 0.0), p, LOOPS, sigma_b, rho), d)
        if n is not None and n <= FAMILIES:
            return d
    return None


def main() -> None:
    rates = family_rates()
    n_state = 12
    p = st.mean(rates.values())
    binom = st.mean([r * (1 - r) / n_state for r in rates.values()])
    sigma_b = math.sqrt(max(0.0, st.variance(rates.values()) - binom))
    rows = {f"rho {rho}": mde(p, sigma_b, rho) for rho in (TP.RHO_PODB, 0.0)}
    planning = rows[f"rho {TP.RHO_PODB}"]
    rec = {"rule": "GPC_PLAN.md §19.115 item 5: the N2 MDE at 48 x 4 from Stage A's delivered W0 base rate and "
                   "variance; stage C's supplier arm runs only if it is 0.20 or less (§19.137)",
           "families_in_stage_a": len(rates), "states_per_family": n_state,
           "delivered_fa_base_rate": round(p, 4), "between_family_sd_true": round(sigma_b, 4),
           "mde_80pct": {k: (round(v, 3) if v is not None else None) for k, v in rows.items()},
           "bar": BAR, "clears": planning is not None and planning <= BAR,
           "note": "the pairing correlation is the planning value; the rho 0 row is the conservative bound"}
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
