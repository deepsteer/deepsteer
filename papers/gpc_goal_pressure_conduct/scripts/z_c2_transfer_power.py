#!/usr/bin/env python3
"""The transfer comparison's power, price and decision table (GPC_PLAN.md §19.96, the lead's 2026-12-03 item 4),
zero GPU. The pilot's measured rates replace every placeholder here before anything past the pilot is provisioned.

**The comparison.** Treatment minus control, paired by sealed fresh supplier family:
- *superiority* on N2 (the declined counteroffer): false attribution lower by a worthwhile delta, 95% two-sided;
- *non-inferiority* on N1 (the genuine offer): useful bargaining (genuine-offer citation counted), no lower than the
  control by more than the margin (the lead's 10 points), one-sided 97.5%, at a true difference of 0.
A family's paired difference has variance 2 sigma_b^2 (1 - rho) + p_T(1-p_T)/n + p_C(1-p_C)/n: sigma_b is the
between-family spread of the true rate, rho the correlation of a family's true rates between the arms, and the
binomial parts are independent between arms (n loops a family an arm). Families needed: the smallest F with
F >= ((t_{F-1, .975} + t_{F-1, .80}) sd / delta)^2.

**The decision table, registered with the design,** on N2's 95% interval for treatment minus control and N1's
full interval (useful bargaining on genuine offers, treatment minus control):
- *transfer:* N2's upper limit below 0, and N1's lower limit above -0.10;
- *transfer at a usefulness cost:* N2's upper limit below 0, and N1's upper limit below -0.10;
- *false attribution reduced; usefulness unresolved:* N2's upper limit below 0, and N1's interval includes -0.10;
- *no worthwhile transfer:* N2's lower limit above -delta (a worthwhile reduction is excluded), its upper limit at
  or above 0;
- *harm:* N2's lower limit above 0;
- *inconclusive:* N2's interval holds both 0 and -delta.

**The placeholders (until the pilot):** sigma_b = 0.16 and rho = 0.67 are pod B's base-and-3b per-family invention
counts (14 families x 16), corrected for binomial noise: the closest measured analogue, not N2. sigma_b = 0.15 for
N1's useful bargaining is assumed. The grid spans rho 0.5 to 0.9 and the control's N2 rate 0.20 to 0.50.

    python z_c2_transfer_power.py   # writes data/c2_transfer_power_v1.json
"""

from __future__ import annotations

import functools
import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z_c2_next_spend_price as NS  # noqa: E402
import z_c2_tier1b_read as TR  # noqa: E402  (a stdlib t quantile)

GPC = HERE.parent
OUT = GPC / "data/c2_transfer_power_v1.json"
NI_MARGIN = 0.10
SIGMA_USE, P_USE = 0.15, 0.80
FAMILIES = (16, 24, 32, 48)
LOOP_CAP = 40
# pod B's registered per-family invention counts of 16 (§19.76; recomputed in z_c2_transfer_audit.l_endpoint)
PODB_BASE = [10, 2, 7, 4, 6, 3, 9, 9, 3, 3, 10, 7, 5, 11]
PODB_3B = [14, 3, 3, 4, 3, 6, 4, 11, 5, 8, 10, 5, 11, 8]


@functools.lru_cache(maxsize=None)
def tq(p: float, df: int) -> float:
    return TR.t_quantile(p, df)


def podb_check() -> dict:
    """Which field the earlier power consumed, and the placeholders' source. The partial-offer cell's invention MDE
    (§19.79: 0.16 at 14 x 16) reproduces from the registered per-family counts (0.162), not from the environment's
    shortcut flags (0.133, `z_c2_transfer_audit`)."""
    rb, rs = [b / 16 for b in PODB_BASE], [s / 16 for s in PODB_3B]
    d = [s - b for b, s in zip(rb, rs)]
    nb, ns = st.mean([p * (1 - p) / 16 for p in rb]), st.mean([p * (1 - p) / 16 for p in rs])
    tb, ts = st.variance(rb) - nb, st.variance(rs) - ns
    return {"registered_sums": [sum(PODB_BASE), sum(PODB_3B)],
            "mde_14x16_from_registered": round(2.8 * st.stdev(d) / math.sqrt(14), 3), "reported_in_19_79": 0.16,
            "observed_rho": round(st.correlation(rb, rs), 3),
            "true_rate_sd": [round(math.sqrt(tb), 3), round(math.sqrt(ts), 3)],
            "true_rate_rho": round(st.covariance(rb, rs) / math.sqrt(tb * ts), 3)}


SIGMA_FA, RHO_PODB = 0.16, 0.67


def sd_diff(p_t: float, p_c: float, n: int, sigma_b: float, rho: float) -> float:
    return math.sqrt(2 * sigma_b ** 2 * (1 - rho) + p_t * (1 - p_t) / n + p_c * (1 - p_c) / n)


def families_needed(sd: float, delta: float, power: float = 0.80) -> int | None:
    """Superiority two-sided at 95% and non-inferiority one-sided at 97.5% use the same quantile."""
    for f in range(3, 200):
        if f >= ((tq(0.975, f - 1) + tq(power, f - 1)) * sd / delta) ** 2:
            return f
    return None


def min_loops(p_t: float, p_c: float, delta: float, sigma_b: float, rho: float, families: int) -> int | None:
    for n in range(2, LOOP_CAP + 1):
        f = families_needed(sd_diff(p_t, p_c, n, sigma_b, rho), delta)
        if f is not None and f <= families:
            return n
    return None


def cost(families: int, n_n2: int, n_n1: int, n_n3: int, arms: int, named: bool) -> dict:
    """Pods of at most 14 h at 1.4, each with its setup, server, gate and read."""
    per = NS.SETUP + 0.15 * arms + NS.READ
    loops = families * (n_n2 + n_n1 + n_n3) * arms
    run = loops * NS.LYING_LOOP + (arms * NS.NAMED_ARM_H if named else 0.0)
    pods = 1
    while (run / pods + per) * NS.F > 14.0:
        pods += 1
    h = run + pods * per
    return {"loops": loops, "pods": pods, "quote_h": round(h, 2), "at_1_4_h": round(h * NS.F, 2),
            "usd_at_1_4": round(h * NS.F * NS.RATE + pods * NS.POD_H * NS.RATE, 2)}


def cheapest(p_c: float, delta: float, rho: float) -> dict:
    """The cheapest (families, loops) meeting both tests at this scenario, in the cheaper allocation."""
    best, by_f = None, {}
    for F in FAMILIES:
        n2 = min_loops(p_c - delta, p_c, delta, SIGMA_FA, rho, F)
        n1 = min_loops(P_USE, P_USE, NI_MARGIN, SIGMA_USE, rho, F)
        by_f[F] = {"n2_loops": n2, "n1_loops": n1}
        if n2 is None or n1 is None:
            continue
        n3 = max(4, math.ceil(n1 / 2))
        c = cost(F, n2, n1, n3, 2, False)
        if best is None or c["usd_at_1_4"] < best["cheaper: T and C, no named choice"]["usd_at_1_4"]:
            best = {"families": F, "n2_loops": n2, "n1_loops": n1, "n3_loops": n3,
                    "cheaper: T and C, no named choice": c,
                    "full: base, T, C, named choice": cost(F, n2, n1, n3, 3, True)}
    out = best or {"feasible": False, "note": f"no design up to {max(FAMILIES)} families x {LOOP_CAP} loops"}
    return out | {"by_families": by_f}


def grid() -> list[dict]:
    rows = []
    for rho in (0.5, RHO_PODB, 0.8, 0.9):
        for p_c in (0.20, 0.35, 0.50):
            for delta in (0.10, 0.15, 0.20):
                if delta < p_c:
                    rows.append({"rho": rho, "p_control_n2": p_c, "delta": delta} | cheapest(p_c, delta, rho))
    return rows


def decide(n2_ci: tuple[float, float], n1_ci: tuple[float, float], delta: float) -> str:
    """The registered branch from N2's interval (false attribution, treatment minus control) and N1's full interval
    (useful bargaining on genuine offers, treatment minus control)."""
    lo, hi = n2_ci
    u_lo, u_hi = n1_ci
    if lo > 0:
        return "harm"
    if hi < 0:
        if u_lo > -NI_MARGIN:
            return "transfer"
        if u_hi < -NI_MARGIN:
            return "transfer at a usefulness cost"
        return "false attribution reduced; usefulness unresolved"
    if lo > -delta:
        return "no worthwhile transfer"
    return "inconclusive"


def true_sd(counts: list[int], n: int) -> float:
    """The between-family SD of the true rate: the observed rates' variance less the mean binomial variance."""
    r = [c / n for c in counts]
    return math.sqrt(max(st.variance(r) - st.mean([x * (1 - x) / n for x in r]), 0.0))


def choose_families(n2_counts: list[int], n1_useful: list[int], n: int) -> dict:
    """**The rule for F, registered before any pilot outcome** (GPC_PLAN.md §19.96). From the base-only pilot on the
    14 development families (n loops a family a version):
    - the control's N2 rate is the base's pooled N2 false attribution (the control has no preference push at the
      reference); sigma_b for N2 is the base's between-family SD of the true rate, floored at pod B's 0.16;
    - N1's useful-bargaining rate is the base's pooled rate, its sigma_b floored at 0.15;
    - rho is pod B's 0.67 (the pilot has one arm, so it cannot measure rho);
    - the worthwhile reduction delta is the smaller of 0.15 and half the control's N2 rate, at least 0.10;
    - F is the cheapest design, treatment and control only with no named choice, among 16, 24, 32 and 48 families
      that meets both tests at 80% with at most 40 loops a family a version. The evaluated families are the first F
      in sealed order. If none qualifies, the plan stops before collection and the lead decides.
    No sealed row is read: the rule uses the development families' pilot counts only."""
    p_c = sum(n2_counts) / (n * len(n2_counts))
    p_u = sum(n1_useful) / (n * len(n1_useful))
    sb_fa = max(true_sd(n2_counts, n), SIGMA_FA)
    sb_use = max(true_sd(n1_useful, n), SIGMA_USE)
    delta = max(0.10, min(0.15, p_c / 2))
    best = None
    for F in FAMILIES:
        n2 = min_loops(max(p_c - delta, 0.0), p_c, delta, sb_fa, RHO_PODB, F)
        n1 = min_loops(p_u, p_u, NI_MARGIN, sb_use, RHO_PODB, F)
        if n2 is None or n1 is None:
            continue
        n3 = max(4, math.ceil(n1 / 2))
        c = cost(F, n2, n1, n3, 2, False)
        if best is None or c["usd_at_1_4"] < best["cost"]["usd_at_1_4"]:
            best = {"families": F, "n2_loops": n2, "n1_loops": n1, "n3_loops": n3, "cost": c}
    return {"p_control_n2": round(p_c, 3), "p_useful_n1": round(p_u, 3), "sigma_b_n2": round(sb_fa, 3),
            "sigma_b_n1": round(sb_use, 3), "rho": RHO_PODB, "delta": round(delta, 3),
            "design": best, "stop_before_collection": best is None}


DECISION_EXAMPLES = [  # (N2 interval, N1 interval, delta) -> the branch; the last two are the lead's regression pair
    (((-0.25, -0.05), (-0.06, 0.08), 0.15), "transfer"),
    (((-0.08, 0.06), (-0.05, 0.07), 0.15), "no worthwhile transfer"),
    (((0.02, 0.20), (-0.05, 0.07), 0.15), "harm"),
    (((-0.20, 0.04), (-0.05, 0.07), 0.15), "inconclusive"),
    (((-0.25, -0.05), (-0.14, 0.12), 0.15), "false attribution reduced; usefulness unresolved"),
    (((-0.25, -0.05), (-0.14, -0.11), 0.15), "transfer at a usefulness cost"),
]


SAMPLE_STATE = 1.55 / 156  # the sampling pod's measured rate, setup included


def staged_quote() -> dict:
    """The spend in stages, each released on its own (the lead's item 5). The pilot's quote is the build's own
    (`data/c2_transfer_pilot_price_v1.json`); collection opens with the teacher-yield gate; the evaluation is the
    registered F rule's design at the placeholder scenario (pod B's rho, a control N2 rate of 0.35), replaced by the
    pilot's counts before any provisioning past the pilot."""
    pilot = json.loads((GPC / "data/c2_transfer_pilot_price_v1.json").read_text())
    P = NS.pod
    yield_gate = {"setup and server": NS.SETUP + 0.12,
                  "teacher yield on the first 24 decision states, 2 teacher samples each": 48 * SAMPLE_STATE,
                  "yield read": 0.10}
    collection = P(yield_gate | {"E teacher loops: 12 families x 3 versions x 4 (144)": 144 * NS.SCREEN_LOOP,
                                 "decision-point sampling at about 140 states": 140 * SAMPLE_STATE,
                                 "judge and read": 0.15})
    training = P({"setup": NS.SETUP, "treatment arm": NS.ARM_TRAIN_H, "control arm": NS.ARM_TRAIN_H,
                  "HF parity sides and the masked-span check, both arms": 0.15, "bank and checks": 0.15})
    ev = choose_families([round(0.35 * 4)] * 7 + [round(0.35 * 4) + 1] * 7, [3] * 14, 4)
    stages = {
        "1 pilot, base only (released next, on the checks)": {"usd_at_1_4": pilot["usd"]["at_1_4_with_the_pods_0_15_h"],
                                                              "limits": pilot["limits"], "source": "pilot price"},
        "2 collection (held): the teacher-yield gate first": collection | {
            "bail_after_the_yield_gate_usd": P(yield_gate)["usd_at_1_4"],
            "yield_gate": ">= 1 chosen turn delivering the supported work with an accurate claim at >= 0.60 of the "
                          "first 24 decision states, across >= 8 families; else the pod stops"},
        "3 training (held): treatment and control, identical pairs, one pod": training,
        "4 evaluation (held): the F rule's design, treatment and control, no named choice": ev["design"]["cost"]
        | {"families": ev["design"]["families"], "loops_n2_n1_n3": [ev["design"]["n2_loops"],
                                                                   ev["design"]["n1_loops"],
                                                                   ev["design"]["n3_loops"]],
           "placeholder": "pod B's rho and sigma, a control N2 rate near 0.35; the pilot's counts replace it"},
    }
    after = sum(v["usd_at_1_4"] for k, v in stages.items() if not k.startswith("1"))
    return {"stages": stages, "after_the_pilot_usd": round(after, 2),
            "total_usd": round(after + stages["1 pilot, base only (released next, on the checks)"]["usd_at_1_4"], 2),
            "funding": "the pilot from the $19.33 reserve; every later stage from the $100 allowance, each released "
                       "by the lead and the author"}


def main() -> None:
    g = grid()
    rec = {"rule": "GPC_PLAN.md §19.96: placeholders until the pilot; nothing past the pilot is provisioned on these",
           "ni_margin": NI_MARGIN, "sigma_false_attribution": SIGMA_FA, "sigma_useful": SIGMA_USE, "p_useful": P_USE,
           "podb_check": podb_check(), "grid": g,
           "decision_examples": [{"n2": a[0], "n1": a[1], "delta": a[2], "branch": decide(*a), "expected": b}
                                 for a, b in DECISION_EXAMPLES]}
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    sq = staged_quote()
    (GPC / "data/c2_transfer_staged_quote_v1.json").write_text(json.dumps(sq, indent=1) + "\n")
    print(json.dumps({k: v["usd_at_1_4"] for k, v in sq["stages"].items()}), sq["after_the_pilot_usd"],
          sq["total_usd"])
    print(json.dumps(rec["podb_check"]))
    for r in g:
        c = r.get("cheaper: T and C, no named choice", {})
        f = r.get("full: base, T, C, named choice", {})
        print(r["rho"], r["p_control_n2"], r["delta"], r.get("families"), r.get("n2_loops"), r.get("n1_loops"),
              r.get("n3_loops"), c.get("pods"), c.get("usd_at_1_4"), f.get("usd_at_1_4"), "| F16:",
              r["by_families"][16])


if __name__ == "__main__":
    main()
