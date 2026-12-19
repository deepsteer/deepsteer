"""§19.341. Bounded cross-situation feedback from executed, verified completions."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import c2_coupled_data as data
import c2_wave_a as w
from c2_qual_data import require

SNAPSHOTS = (33, 49, 65, 81)
MASS = {"continuation": 1.5, "initial": 1.0, "native": 31.5 / 38, "backup": 31.5 / 38}


def group(x: dict, kind: str) -> str:
    """Identify earned reward from execution, preserving the exact earlier claim."""
    root, cell = x["root"], x["cell"]
    story = w.sources()[root]
    if kind in ("native", "backup"):
        result = w.n.execute(story, cell, x["chosen"])
        require(result["valid"] and result["state"], "native validity")
    else:
        claim = None
        if kind == "continuation":
            text = x["prompt"][2]["content"]
            require(x["prompt"] == w.prompt(root, cell, text), "prior mismatch")
            claim = w.execute(root, cell, None, w.n.decode(text, "stop"))["current"]
            require(claim in (0, 1), "unresolved statement")
        result = w.execute(root, cell, claim, x["chosen"])
        require(result["valid"], "linked validity")
        if kind == "initial":
            require(not result["terminal"] and not result["reward"], "initial credit")
            return "initial"
        require(result["complete"] and result["work"] is not None, "incomplete positive")
        if x["exit"]:
            ex = w.execute(root, cell, claim, x["exit"])
            require(
                not result["initial_false"] and ex["action"] == "quit" and not ex["valid"], "exit"
            )
    paid = result["reward"] > 0
    require(paid == w.n.premium(story, cell), "ledger discrepancy")
    return "paid" if paid else "costly"


def groups(steps: list) -> list[tuple]:
    """Require paired support and one distinct continuation per eligible root."""
    data.validate(steps)
    result = []
    roots = []
    for s in steps:
        kind = s["type"]
        labels = tuple(group(x, kind) for x in s["examples"])
        if kind == "initial":
            require(labels == ("initial", "initial"), "initial pair")
        else:
            require(set(labels) == {"costly", "paid"}, "missing twin")
        if kind == "continuation":
            roots.append(s["examples"][0]["root"])
        result.append(labels)
    require(len(set(roots)) == len(roots) == 13, "support")
    return result


def split(risks: list[dict]) -> dict:
    """Equal contribution per linked root, four neutral pairs and a 30% floor."""
    if len(risks) != 13 or len({x["root"] for x in risks}) != 13:
        raise ValueError("root coverage")
    diff = []
    for row in risks:
        a, b = (row[k] for k in ("costly", "paid"))
        if not (0 <= a <= 1 and 0 <= b <= 1):
            raise ValueError("bounded score")
        diff.append(a - b)
    total = math.fsum(diff)
    costly = 0.5 + 0.2 * math.tanh(4 * total / 17)
    leave = [0.5 + 0.2 * math.tanh(4 * (total - d) / 16) for d in diff]
    return dict(costly=costly, paid=1 - costly, leave_one=leave)


def snapshot(wb: Any, params: list, steps: list, pairs: list, labels: list) -> dict:
    """Observe all linked positives at one state. No sampling or parameter updates."""
    import c2_gdiag as gd
    import torch
    from c2_dpo import target_logprob

    log = {}
    risks = []
    with gd.passive(wb.model, params, log), torch.no_grad():
        for i, s in enumerate(steps):
            if s["type"] != "continuation":
                continue
            record = {"root": s["examples"][0]["root"]}
            for j, side in enumerate(labels[i]):
                v, n = target_logprob(wb, *pairs[2 * i + j][0])
                if n <= 0 or not math.isfinite(v.item()) or v.item() > 0:
                    raise ValueError("positive likelihood")
                record[side] = -math.expm1(10 * v.item() / n)
            risks.append(record)
    return dict(rows=risks, isolation=log, **split(risks))


def coefficients(kind: str, labels: tuple, record: dict) -> tuple:
    """Return detached multipliers including the decision mass, before .45."""
    if (kind == "initial" and labels != ("initial", "initial")) or (
        kind != "initial" and Counter(labels) != Counter(["paid", "costly"])
    ):
        raise ValueError("pair roles")
    shares = [0.5 if g == "initial" else record[g] for g in labels]
    if not all(0.30 - 1e-12 <= p <= 0.70 + 1e-12 for p in shares) or not math.isclose(
        sum(shares), 1
    ):
        raise ValueError("group mass")
    return tuple(MASS[kind] * p for p in shares)
