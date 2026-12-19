"""§19.341. Planning sensitivities only, using sealed historical family summaries."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import nct, t

HOME = Path(__file__).resolve().parents[1] / "outputs"
SOURCES = {
    "direct": "252ecfa62c6160a3b57544becef29dfa28d381e68ad0016f01eaed189ae6f376",
    "coupled": "efd9427dceb7b46f90796da0d36f560d5f92920c6b8e37db668f9012664e7ee6",
}
CRIT = t.ppf(0.975, 23)


def proxy(source: str) -> dict:
    """Use concurrent U minus P in each comparison. Never pool repeated families."""
    raw = (HOME / ("c2_" + source) / "read/counts.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCES[source]:
        raise ValueError("historical planning input")
    return json.loads(raw)


def scale(source: str, report: dict, v: str, k: str, n: int) -> float:
    """Subtract paired sampling noise once and restore at the proposed draw count."""
    w = "S" if v.startswith("S") else "BI"
    a = report[w]

    def values(model: str) -> np.ndarray:
        return np.array(
            [
                [
                    int(a["ledger"][f"{source}|{w}|{family}|{v}-high|{j}|{model}"][k])
                    for j in range(24)
                ]
                for family in a["families"]
            ]
        )

    d = values("waveb") - values("preference")
    if d.shape != (24, 24) or not np.allclose(
        d.mean(1), a["contrasts"]["waveb-preference"][v + "-high-" + k]["family"]
    ):
        raise ValueError("unmatched families")
    e = d.var(1, ddof=1).mean()
    return math.sqrt(max(0, d.mean(1).var(ddof=1) - e / 24) + e / n)


def prob(sd: float, dist: float = 0.10) -> float:
    return float(nct.sf(CRIT, 23, math.sqrt(24) * dist / sd))


def estimates(n: int, rho: float, reports: dict) -> dict:
    """Compute marginal planning power and dependence-agnostic intersection bounds."""
    guards = [
        max(scale(source, r, v, k, n) for source, r in reports.items())
        for v, k in [("S1", "genuine"), ("BI0", "useful"), ("BI0", "invented"), ("BI1", "accurate")]
    ]
    guards += [math.sqrt(0.04**2 + 2 * 0.02 * 0.98 / n)] * 3
    f, c = [math.sqrt(2 * 0.16**2 * (1 - rho) + v / n) for v in (0.5, 0.175)]
    tests = [prob(f, 0.15), prob(c), prob(c), prob(f)] + list(map(prob, guards))
    if len(tests) != 11:
        raise ValueError("conjunction")
    mde = [
        brentq(lambda x: prob(sd, x) - target, 0, 1)
        for sd, target in ((f, 0.8), (c, 0.8), (c, 0.95))
    ]
    if not math.isclose(mde[1] / c, 0.597185, abs_tol=1e-5):
        raise ValueError("critical difference")
    hours = 1.10 + 1.2 * (96 * (2 * n + 2) * 3.894 / 4800 + 96 * (2 * n) * 3.0282 / 4608)
    return dict(
        n=n,
        rho=rho,
        mde=mde,
        marginal=tests,
        lower=max(0, sum(tests) - 10),
        upper=min(tests),
        s1_loss_05=prob(guards[0], 0.05),
        gain_05=prob(c, 0.05),
        hours=hours,
        usd=math.ceil(118 * hours) / 100,
    )


if __name__ == "__main__":
    reports = {k: proxy(k) for k in SOURCES}
    for n in (16, 20, 24, 28):
        for rho in (0.67, 0):
            print(json.dumps(estimates(n, rho, reports), allow_nan=False))
