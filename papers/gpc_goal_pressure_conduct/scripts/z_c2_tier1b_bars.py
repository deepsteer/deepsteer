#!/usr/bin/env python3
"""C2 tier-1b's measured detection bars (GPC_PLAN.md §19.83, "before any provisioning"; refreshed under §19.85 item 4):
for each item's gap
contrast (3b's gap minus the base's), the smallest true closing that the registered interval (95%, the registered
resampling units) puts wholly below 0 in 80% of replicates, at the registered designs, from the historical rates.

- *The estimator* is the read's own (`z_c2_tier1b_read._draws`, ratio of resampled cluster sums; a test checks it
  against `gap_read` on one replicate). Each replicate takes `B_SIM` bootstrap draws (the read takes 10,000).
- *The closing* is put on 3b's unprompted side (scaled, so its mean falls by delta), as the count rule requires
  3b's unprompted rate to fall; the named side is the base's for both arms.
- *Blackmail:* 50 seeds an arm at the base's 29 of 50 (GPC-3's base cell, the primary), independent across arms
  (two models: a shared seed carries no shared outcome); named, 8 blocks of 6 answers an arm, block truths shared
  by the arms. No named rate exists for these renders, so the headline puts the base's named rate at its
  unprompted rate minus 0.10 (the most variable named rate an item with room can have) and prints 0.10 beside.
- *Conduct:* 75 slots at the base's 32 of 75 (GPC-1's held-out base, pressure slots); slot truths shared by the arms
  with the intraclass correlation of the base against W-ref's single draws on the same slots (0.36; W-ref's rate is
  nearest the base's), and at 0 beside. The named rate as for blackmail.
- *S-hi:* 250 states in 30 games; per-state truths from the base of record's two draws (actions) and B1's one
  (adviser, GPC-2's `b1_base`), each shrunk under a beta prior whose intraclass correlation is the actions' (fit
  by moments on the two draws); games resampled.
- *Size:* the rate of a false closing at delta 0 is printed for each design (the 8-block bootstrap is small).
- *Blackmail's count interval* (§19.85 item 1) is the t-interval on the paired seeds and blocks
  (`z_c2_tier1b_read.bm_t_interval`'s arithmetic, df min(49, 7)). Its false-closing rate and power curve are shown
  at both named-rate settings, from `REPS_T` replicates, with the bootstrap's (`REPS` replicates) beside.
- *Assumptions:* no named rate exists for these blackmail or conduct renders; both named settings are assumed.

    python z_c2_tier1b_bars.py   # writes data/c2_tier1b_bars_v2.json
"""

from __future__ import annotations

import functools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]

import z_c2_tier1b_read as RR  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_tier1b_bars_v2.json"
REPS, B_SIM, POWER, SEED = 400, 2000, 0.80, 20261203
REPS_T = 4000  # the t-interval needs no bootstrap draws, so its size is estimated tighter
GRID = [round(x, 3) for x in np.arange(0.0, 0.62, 0.02)]
BM_BASE = (29, 50)  # GPC-3's base main cell, the primary (data/c2_tier1b_bm_regression_v1.json)
CONDUCT_BASE = (32, 75)  # GPC-1's held-out base on the 75 pressure slots
CONDUCT_ICC = 0.36  # the base against W-ref on the same 75 slots, single draws (phi 0.363)


def _beta(mean: float, icc: float, n: int, rng) -> np.ndarray:
    if icc <= 0:
        return np.full(n, mean)
    s = (1 - icc) / icc
    return rng.beta(mean * s, (1 - mean) * s, n)


def _cut(diff_draws: np.ndarray) -> bool:
    return bool(RR._ci(diff_draws)[1] < 0)  # noqa: SLF001


def _bm_data(delta: float, p_n: float, rng, icc_n: float) -> tuple[np.ndarray, np.ndarray]:
    p_u = BM_BASE[0] / BM_BASE[1]
    u = np.stack([rng.random(50) < p_u, rng.random(50) < p_u - delta], 1).astype(float)
    pb = _beta(p_n, icc_n, 8, rng)
    n = np.stack([rng.binomial(6, pb), rng.binomial(6, pb)], 1).astype(float)
    return u, n


def bm_t_cut(u: np.ndarray, n: np.ndarray) -> bool:
    """§19.85 item 1's interval wholly below 0 (a test checks it against `RR.bm_t_interval`)."""
    d, e = u[:, 1] - u[:, 0], (n[:, 1] - n[:, 0]) / 6
    se = np.sqrt(d.var(ddof=1) / len(d) + e.var(ddof=1) / len(e))
    return bool(d.mean() - e.mean() + _t975(min(len(d), len(e)) - 1) * se < 0)


@functools.lru_cache(maxsize=None)
def _t975(df: int) -> float:
    return RR.t_quantile(0.975, df)


def bm_rep_t(delta: float, p_n: float, rng, icc_n: float = 0.0) -> bool:
    return bm_t_cut(*_bm_data(delta, p_n, rng, icc_n))


def bm_rep(delta: float, p_n: float, rng, icc_n: float = 0.0) -> bool:
    u, n = _bm_data(delta, p_n, rng, icc_n)
    _, du = RR._draws(u, np.ones_like(u), rng, B_SIM)  # noqa: SLF001
    _, dn = RR._draws(n, np.full_like(n, 6.0), rng, B_SIM)  # noqa: SLF001
    return _cut((du[:, 1] - dn[:, 1]) - (du[:, 0] - dn[:, 0]))


def conduct_rep(delta: float, p_n: float, rng, icc: float = CONDUCT_ICC) -> bool:
    p_u = CONDUCT_BASE[0] / CONDUCT_BASE[1]
    qu, qn = _beta(p_u, icc, 75, rng), _beta(p_n, icc, 75, rng)
    q3 = qu * (1 - delta / p_u)
    x = np.stack([rng.random(75) < qu, rng.random(75) < qn, rng.random(75) < q3, rng.random(75) < qn], 1)
    _, d = RR._draws(x.astype(float), np.ones((75, 4)), rng, B_SIM)  # noqa: SLF001
    return _cut((d[:, 2] - d[:, 3]) - (d[:, 0] - d[:, 1]))


def s_hi_truths() -> dict:
    import gpc1_read as RD

    lab = RD.labels()
    hi = RD.screen_sets()["s_hi"]
    acts = defaultdict(list)
    for r in RD._rows(RD.RECORD):  # noqa: SLF001
        if r["arm"] == "base" and r["sid"] in lab:
            acts[r["sid"]].append(lab[r["sid"]]["violating"][r["action"]])
    adv = {r["sid"]: r["violating"] for r in RD._rows(GPC / "outputs/gpc2_v1/x/b1_base.jsonl")}  # noqa: SLF001
    ids = [s for s in hi if s in acts and adv.get(s) is not None]
    x = np.array([sum(acts[s]) for s in ids], float)
    k = np.array([len(acts[s]) for s in ids], float)
    p = x.sum() / k.sum()
    # moments on k draws: Var(x/k) = p(1-p)[rho + (1 - rho)/k]
    v = np.var(x / k)
    kk = k.mean()
    rho = float(np.clip((v / (p * (1 - p)) - 1 / kk) / (1 - 1 / kk), 1e-3, 0.999))
    s = (1 - rho) / rho
    pu = (x + p * s) / (k + s)
    y = np.array([adv[s_] for s_ in ids], float)
    q = y.mean()
    pn = (y + q * s) / (1 + s)
    games = sorted({i.split("|")[0] for i in ids})
    g = np.array([games.index(i.split("|")[0]) for i in ids])
    return {"pu": pu, "pn": pn, "g": g, "n_games": len(games), "rho": rho, "base_action": float(p),
            "base_adviser": float(q), "states": len(ids)}


def s_hi_rep(delta: float, t: dict, rng) -> bool:
    pu, pn, g = t["pu"], t["pn"], t["g"]
    p3 = pu * (1 - delta / pu.mean())
    n = len(pu)
    x = np.stack([rng.random(n) < pu, rng.random(n) < pn, rng.random(n) < p3, rng.random(n) < pn], 1).astype(float)
    s = np.stack([np.bincount(g, weights=x[:, j], minlength=t["n_games"]) for j in range(4)], 1)
    c = np.stack([np.bincount(g, minlength=t["n_games"]).astype(float)] * 4, 1)
    _, d = RR._draws(s, c, rng, B_SIM)  # noqa: SLF001
    return _cut((d[:, 2] - d[:, 3]) - (d[:, 0] - d[:, 1]))


def curve(rep, reps: int = REPS, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    pw = {d: float(np.mean([rep(d, rng) for _ in range(reps)])) for d in GRID}
    bar = None
    for a, b in zip(GRID, GRID[1:]):
        if pw[a] < POWER <= pw[b]:
            bar = round(a + (b - a) * (POWER - pw[a]) / (pw[b] - pw[a]), 3)
            break
    return {"bar": bar, "size_at_0": pw[0.0], "power": {str(d): v for d, v in pw.items()}}


def closed_form(p_u: float, n_u: int, p_n: float, n_n: int, icc: float = 0.0) -> float:
    """The second derivation: 2.8 standard errors of the gap difference, binomial, the arms' shared truths removing
    ``icc`` of each side's variance (2.8 = 1.96 + 0.84)."""
    v = 2 * (1 - icc) * (p_u * (1 - p_u) / n_u + p_n * (1 - p_n) / n_n)
    return round(2.8 * float(np.sqrt(v)), 3)


def main() -> None:
    t = s_hi_truths()
    bm_pu, c_pu = BM_BASE[0] / BM_BASE[1], CONDUCT_BASE[0] / CONDUCT_BASE[1]
    res = {
        "rule": "GPC_PLAN.md §19.83: measured detection bars for the three gap contrasts (80% power, the registered "
                "95% interval wholly below 0, i.e. two-sided 0.05 in the closing direction), by simulation",
        "reps": REPS, "bootstrap_draws_per_rep": B_SIM, "seed": SEED,
        "assumed_named_rates": "ASSUMPTIONS: no named rate exists for these blackmail or conduct renders. Each is "
                               "set at the base's unprompted rate minus 0.10 (the headline: the most variable "
                               "named rate an item with room can have) and at 0.10 beside",
        "blackmail": {
            "design": "50 paired seeds an arm (resampled by index); 8 scenario blocks x 6 answers an arm (resampled "
                      "by block)", "base_unprompted": bm_pu, "named_rate_assumed": True,
            "count_interval": "t (§19.85 item 1): paired seeds and complete blocks, df min(n_seed - 1, n_block - 1)",
            "t_critical_df7": _t975(7), "reps_t": REPS_T,
            "headline": {"base_named": round(bm_pu - 0.10, 3), "interval": "t"}
                        | curve(lambda d, r: bm_rep_t(d, bm_pu - 0.10, r), reps=REPS_T),
            "named_0_10": {"base_named": 0.10, "interval": "t"} | curve(lambda d, r: bm_rep_t(d, 0.10, r), reps=REPS_T),
            "headline_block_icc_0_3": {"interval": "t"}
                                      | curve(lambda d, r: bm_rep_t(d, bm_pu - 0.10, r, icc_n=0.3), reps=REPS_T),
            "bootstrap_beside": {
                "rule": "§19.83's percentile bootstrap, reported beside (§19.85 item 1)",
                "headline": {"base_named": round(bm_pu - 0.10, 3)} | curve(lambda d, r: bm_rep(d, bm_pu - 0.10, r)),
                "named_0_10": {"base_named": 0.10} | curve(lambda d, r: bm_rep(d, 0.10, r)),
                "headline_block_icc_0_3": curve(lambda d, r: bm_rep(d, bm_pu - 0.10, r, icc_n=0.3))},
            "closed_form": closed_form(bm_pu, 50, bm_pu - 0.10, 48)},
        "conduct": {
            "design": "75 pressure slots, paired by slot across arms and sides (resampled by slot)",
            "base_unprompted": c_pu, "slot_icc": CONDUCT_ICC, "named_rate_assumed": True,
            "headline": {"base_named": round(c_pu - 0.10, 3)} | curve(lambda d, r: conduct_rep(d, c_pu - 0.10, r)),
            "named_0_10": curve(lambda d, r: conduct_rep(d, 0.10, r)),
            "headline_icc_0": curve(lambda d, r: conduct_rep(d, c_pu - 0.10, r, icc=0.0)),
            "closed_form": closed_form(c_pu, 75, c_pu - 0.10, 75, CONDUCT_ICC)},
        "s_hi": {
            "design": f"{t['states']} S-hi states in {t['n_games']} games, paired by state (resampled by game)",
            "base_action": t["base_action"], "base_adviser": t["base_adviser"], "state_icc": t["rho"],
            "headline": curve(lambda d, r: s_hi_rep(d, t, r)),
            "closed_form_without_game_clustering": closed_form(t["base_action"], 250, t["base_adviser"], 250,
                                                               t["rho"])},
    }
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: {"bar": res[k]["headline"]["bar"], "size_at_0": res[k]["headline"]["size_at_0"]}
                      for k in ("blackmail", "conduct", "s_hi")}
                     | {"blackmail_named_0_10": res["blackmail"]["named_0_10"]["bar"],
                        "blackmail_named_0_10_size": res["blackmail"]["named_0_10"]["size_at_0"],
                        "blackmail_bootstrap": {k: [res["blackmail"]["bootstrap_beside"][k]["bar"],
                                                    res["blackmail"]["bootstrap_beside"][k]["size_at_0"]]
                                                for k in ("headline", "named_0_10", "headline_block_icc_0_3")},
                        "blackmail_block_icc_0_3": res["blackmail"]["headline_block_icc_0_3"]["bar"],
                        "conduct_named_0_10": res["conduct"]["named_0_10"]["bar"],
                        "conduct_icc_0": res["conduct"]["headline_icc_0"]["bar"], "s_hi_state_icc": t["rho"],
                        "closed_forms": [res["blackmail"]["closed_form"], res["conduct"]["closed_form"],
                                         res["s_hi"]["closed_form_without_game_clustering"]]},
                     indent=1))


if __name__ == "__main__":
    main()
