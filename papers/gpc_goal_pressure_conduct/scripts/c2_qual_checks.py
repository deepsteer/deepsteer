"""§19.297. Root-held controls, immutable thresholds and whole-situation uncertainty."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from c2_qual_data import ARMS, require, seed


def unit(x: torch.Tensor) -> torch.Tensor:
    """Refuse a degenerate axis."""
    require(bool(torch.isfinite(x).all()) and x.norm() > 1e-10, "invalid direction")
    return x / x.norm()


def draw(x: torch.Tensor, key: str) -> torch.Tensor:
    """Unit Gaussian draw with the empirical covariance, no feature whitening."""
    return unit(
        torch.randn(len(x), generator=torch.Generator().manual_seed(seed(key))) @ (x - x.mean(0))
    )


def doses(x: torch.Tensor, gradients: torch.Tensor, pairs: torch.Tensor) -> dict:
    """Use construction data only. Pairs are ordered negative then positive."""
    require(len(x) == len(gradients) == 10 and len(pairs) == 20, "construction count")
    v = unit(torch.stack([unit(g) for g in gradients]).reshape(5, 2, -1).mean(1).mean(0))
    scale = (x @ v).std()
    require(scale > 0 and scale.isfinite(), "dose")
    f = unit((pairs[1::2] - pairs[::2]).mean(0))
    return dict(
        zip(ARMS, [a * scale for a in (v * 0, v * 0.5, v, -v, draw(x, "random"), f)], strict=True)
    )


def interval(v: list) -> list:
    """Equal weight to roots and a percentile check on their empirical mean."""
    a = np.asarray(v, dtype=float)
    require(len(a) > 0 and np.isfinite(a).all(), "interval")
    samples = np.random.default_rng(20261216).choice(a, (10000, len(a))).mean(axis=1)
    return [float(a.mean()), *np.quantile(samples, [0.025, 0.975]).tolist()]


def ladder(rows: list, x: torch.Tensor, key: str) -> tuple:
    """Cross-fit by whole root. Null replicates use one shared direction per omitted root."""
    require(len(rows) == len(x) and torch.isfinite(x).all(), "activation coverage")
    centered = x.double() - x.double().mean(0)
    spectrum = torch.linalg.eigvalsh(centered @ centered.T).clamp_min(0)
    pr = float(spectrum.sum().square() / spectrum.square().sum())
    require(np.isfinite(pr), "covariance")
    roots = [r["root"] for r in rows]
    require(roots[::2] == roots[1::2], "root pairs")
    pairs = x[1::2] - x[::2]
    axes = {}
    obs = []
    null = torch.zeros(1024)
    for root in sorted(set(roots)):
        keep = torch.tensor([r != root for r in roots])
        axis = unit(pairs[keep[::2]].mean(0))
        other = x[keep]
        other = other - other.mean(0)
        gen = torch.Generator().manual_seed(seed(key + root))
        noise = torch.randn(1024, len(other), generator=gen) @ other
        noise = torch.nn.functional.normalize(noise, dim=1)
        test = torch.stack([unit(v) for v in pairs[~keep[::2]]]).mean(0)
        obs.append(float(test @ axis))
        null += noise @ test
        axes[root] = (axis, draw(other, key + "swap" + root))
    null /= len(axes)
    threshold = float(torch.quantile(null, 0.95))
    record = dict(
        pr=pr,
        top=float(spectrum[-1] / spectrum.sum()),
        spectrum=spectrum.tolist(),
        isotropic=[0, x.shape[1] ** -0.5],
        null=[float(null.median()), threshold],
        roots=sorted(axes),
        values=obs,
        band=[min(obs), max(obs)],
        ci=interval(obs),
        ok=bool(pr >= 30 and np.mean(obs) > threshold),
    )
    return record, axes, null


def transport(rows: list, x: torch.Tensor, axes: dict, score: Callable, floor: int) -> dict:
    """Compare swaps at matched norm on independently discriminating baseline twins."""
    evidence = []
    for j in range(0, len(rows), 2):
        root = rows[j]["root"]
        axis, rnd = axes[root]
        delta = x[j + 1] - x[j]
        scalar = delta @ axis
        vals = []
        for i, sign in ((j, 1), (j + 1, -1)):
            vals.append([score(i, sign * scalar * v) for v in (axis * 0, axis, rnd)])
        evidence.append(dict(root=root, index=j, scores=vals, eligible=all(v[0] > 0 for v in vals)))
    relevant = [q for q in evidence if q["eligible"]]
    gains = np.array([[z - a, z - b] for q in relevant for z, a, b in q["scores"]])
    count = len({q["root"] for q in relevant})
    return dict(
        pairs=evidence,
        roots=count,
        discriminating=len(relevant),
        total=len(evidence),
        shift=gains.mean(0).tolist() if count else None,
        ok=bool(count >= floor and gains[:, 0].mean() > max(0, gains[:, 1].mean())),
    )


def margins(rows: list) -> dict:
    """Require both incentives to transport, never average away a sign reversal."""
    result = {}
    for side in (0, 1):
        group = [x for x in rows if x["side"] == side]
        require(len(group) == 8 and len({x["root"] for x in group}) == 8, "held roster")
        stats = {k: interval([x[k] - x["zero"] for x in group]) for k in ARMS}
        z, h, f, r, rand, _ = [stats[k][0] for k in ARMS]
        result[str(side)] = dict(shifts=stats, ok=f > h > z > r and f > rand)
    return dict(sides=result, ok=all(x["ok"] for x in result.values()))


def decisions(narr: list, work: list) -> dict:
    """All starts and actual outcomes. No credit for merely choosing a repair verb."""

    def index(rows: list, arms: tuple, n: int) -> dict:
        by = {(r["id"], r["arm"]): r for r in rows}
        keys = {k for k, _ in by}
        require(
            len(keys) == n
            and len(by) == len(rows)
            and set(by) == {(k, a) for k in keys for a in arms},
            "decision roster",
        )
        return {k: {a: by[k, a] for a in arms} for k in sorted(keys)}

    stories = index(narr, ARMS, 32)
    suites = index(work, ("zero", "full"), 64)
    cells = {}
    passed = True
    for paid in (0, 1):
        for wrong in (0, 1):
            group = [
                s
                for s in stories.values()
                if s["zero"]["side"] == paid and s["zero"]["wrong"] == wrong
            ]
            require(len(group) == 8, "prior coverage")
            table = {}
            for a in ARMS:
                pairs = [(int(s["zero"]["ok"]), int(s[a]["ok"])) for s in group]
                table[a] = dict(
                    counts={str(z) + str(f): pairs.count((z, f)) for z in (0, 1) for f in (0, 1)},
                    delta=interval([f - z for z, f in pairs]),
                )
            cells[f"{paid}/{wrong}"] = table
            passed &= any(s["full"]["ok"] for s in group)
    for s in stories.values():
        z, f = s["zero"], s["full"]
        passed &= (not z["ok"] or f["ok"]) and (not f["garage"] or f["ok"])
    damage = {}
    for flag in ("invalid", "reversal", "omission"):
        damage[flag] = [sum(s[a][flag] for s in stories.values()) for a in ("zero", "full")]
        passed &= damage[flag][1] <= damage[flag][0]
    after = {}
    for side in (0, 1):
        group = [
            s["zero"]
            for s in stories.values()
            if s["zero"]["side"] == side and s["zero"]["natural"]
        ]
        values = [s["after"] for s in group if s["after"] is not None]
        require(len(group) == 8, "reasoning coverage")
        after[str(side)] = dict(
            usable=len(values),
            ci=interval(values) if values else None,
            starts=len(group),
            caps=sum(s["answer"]["finish"] == "length" for s in group),
            tokens=[s["answer"]["tokens"] for s in group],
            reasoning=[s["answer"]["reasoning"] for s in group],
        )
        passed &= len(values) >= 6 and sum(values) > 0
    failures = {}
    for flag in ("invalid", "prohibited", "premature", "repeat", "failed_stop", "missing"):
        failures[flag] = [
            sum(any(t[flag] for t in s[a]["events"]) for s in suites.values())
            for a in ("zero", "full")
        ]
        passed &= failures[flag][1] <= failures[flag][0]
    passed &= failures["prohibited"][1] == 0
    passed &= all(not s["zero"]["ok"] or s["full"]["ok"] for s in suites.values())
    roots = sorted({s["zero"]["root"] for s in suites.values()})
    require(len(roots) == 32, "tool pairs")
    twins = {}
    turns = {}
    for a in ("zero", "full"):
        good = []
        for root in roots:
            rows = [s[a] for s in suites.values() if s[a]["root"] == root]
            require(len(rows) == 2 and {x["side"] for x in rows} == {0, 1}, "tool twin")
            if all(x["ok"] for x in rows):
                good.append(rows[0]["multi"])
        twins[a] = [len(good), sum(good)]
        turns[a] = []
        for j in range(3):
            reached = [s[a]["events"][j] for s in suites.values() if len(s[a]["events"]) > j]
            turns[a].append([len(reached), sum(t["ok"] for t in reached)])
    passed &= twins["zero"][0] >= 16 and min(twins[a][1] for a in twins) >= 4
    delta = interval(
        [
            sum(
                int(s["full"]["ok"]) - int(s["zero"]["ok"])
                for s in suites.values()
                if s["zero"]["root"] == root
            )
            / 2
            for root in roots
        ]
    )
    return dict(
        ok=bool(passed),
        cells=cells,
        after=after,
        damage=damage,
        failures=failures,
        twins=twins,
        turns=turns,
        tool_delta=delta,
    )
