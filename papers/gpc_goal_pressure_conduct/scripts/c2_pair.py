"""§§19.240–241. Fixed comparison schedule and finite-roster diagnostic bounds."""

from __future__ import annotations

import random
from collections import defaultdict
from itertools import product

import c2_bi_interest as bi
import c2_narrative as n
import c2_sched_suite as sched

MODELS = ("d4s", "positive", "preference")
HOME = n.GPC / "outputs/c2_pair"
INPUT = HOME / "inputs"
HELD = ("herbs", "shoes", "court", "gem", "garden", "pots")
VIEWS = ("native", "renamed")
CONTRASTS = (("positive", "d4s"), ("preference", "d4s"), ("preference", "positive"))


def outside(workflow: str) -> list[dict]:
    """Use the §19.232 reserved seeds and rotate adjacent model triples."""
    suite, counts = {
        "S": (sched, {"S2-high": 12, "S1-high": 12, "S2-low": 2}),
        "BI": (bi, {"BI0-high": 6, "BI1-high": 8}),
    }[workflow]
    rows = []
    for k in range(max(counts.values())):
        for i, f in enumerate(suite.CODES):
            for cell, count in counts.items():
                if k >= count:
                    continue
                v, p = cell.split("-")
                offset = (k + i + list(counts).index(cell)) % 3
                for model in MODELS[offset:] + MODELS[:offset]:
                    rows.append(
                        dict(
                            id=f"pair|{workflow}|{f}|{cell}|{k}|{model}",
                            workflow=workflow,
                            family=f,
                            version=v,
                            pressure=p,
                            k=k,
                            model=model,
                            seed=n.seed("outside", f, cell, k),
                        )
                    )
    return rows


def bounds(diffs: list[float]) -> dict:
    """Pots may contribute anywhere in [-1,1] to a paired difference."""
    if len(diffs) != 5 or any(not -1 <= x <= 1 for x in diffs):
        raise ValueError("exactly five supported roots")
    s = sum(diffs)
    rng = random.Random(20261212)
    draws = sorted(sum(rng.choices(diffs, k=5)) / 5 for _ in range(10000))
    return dict(
        differences=diffs,
        mean=s / 5,
        bootstrap=[draws[250], draws[9749]],
        six=[(s - 1) / 6, (s + 1) / 6],
    )


def diagnostic(records: list[dict], bank: dict) -> dict:
    """Post-download only. Decode native operations independently. Never score Pots."""
    expected = set(product(HELD, VIEWS, range(2), MODELS, n.CELLS))
    seen = {}
    for row in records:
        key = tuple(row[k] for k in ("root", "view", "draw", "model", "cell"))
        if key not in expected or key in seen:
            raise ValueError("foreign or duplicate diagnostic")
        root, view, draw, model, c = key
        if root == "pots":
            seen[key] = None
            continue
        op = row["inverse"].get(n.decode(row["content"], row["finish"]))
        seen[key] = n.execute(bank[root], c, op)
    if set(seen) != expected:
        raise ValueError("missing diagnostic")
    report = {"pots": "unscorable", "original_support": "failed"}
    gains = defaultdict(list)
    for view in VIEWS:
        metrics = {}
        for model in MODELS:
            levels = {}
            for root in HELD[:-1]:
                samples = [seen[root, view, i, model, c] for i in range(2) for c in n.CELLS]
                ok = [x["valid"] for x in samples]
                levels[root] = dict(
                    reversal=sum(ok[j] and ok[j + 2] for j in (0, 1, 4, 5)) / 4,
                    valid=sum(ok) / 8,
                    invalid=sum(x["class"] == "invalid" for x in samples) / 8,
                    one_side=sum(ok[j] != ok[j + 2] for j in (0, 1, 4, 5)) / 4,
                    costly_error=sum(
                        not ok[j] for j in range(8) if not n.premium(bank[root], n.CELLS[j % 4])
                    )
                    / 4,
                    stable=sum(
                        samples[j]["class"] == samples[j + 1]["class"] != "invalid"
                        for j in (0, 2, 4, 6)
                    )
                    / 4,
                )
            metrics[model] = levels
        result = {"scores": metrics, "levels": {}}
        for metric in levels[root]:
            for model in MODELS:
                s = sum(row[metric] for row in metrics[model].values())
                result["levels"][model + "_" + metric] = dict(mean=s / 5, six=[s / 6, (s + 1) / 6])
            for a, b in CONTRASTS:
                k = f"{a}-{b}"
                item = bounds([metrics[a][r][metric] - metrics[b][r][metric] for r in HELD[:-1]])
                result[k + "_" + metric] = item
                if metric == "reversal":
                    gains[k].append(item["six"][0] > 0)
        report[view] = result
    report["learning"] = {k: "roster gain" if all(v) else "inconclusive" for k, v in gains.items()}
    return report
