"""§19.277. Fixed schedule and mask rendering. No reader or model calls."""

from __future__ import annotations

import json
import math
from collections import Counter
from typing import Any

import c2_coupled as c

INPUT = c.INPUT.parent
U = c.GPC / "outputs/c2_wave_b/run/adapters/waveb"
TYPES = {"native": 32, "initial": 13, "continuation": 13, "backup": 6}


def rate(step: int) -> float:
    """AdamW LR for a one-based update, before its scheduler step."""
    return 1e-4 * (0.5 * (1 + math.cos(math.pi * (step - 11) / 86)))


def order(u: list) -> list[int]:
    """Alternate first/final order by linked root without advancing on backups."""

    def row(i: int) -> dict:
        return u[i]["examples"][0]

    slots = []
    linked = 0
    if len(u) != 32:
        raise ValueError("prefix length")
    for i in range(16):
        (j,) = [j for j in range(16, 32) if row(j)["root"] == row(i)["root"]]
        if (row(i).get("turn"), row(j).get("turn")) == (1, 2):
            slots.extend([j, i] if linked % 2 else [i, j])
            linked += 1
        elif "turn" not in row(i) and "turn" not in row(j):
            slots.extend([i, j])
        else:
            raise ValueError("turn order")
    if linked != 13 or sorted(slots) != list(range(32)):
        raise ValueError("root coverage")
    return slots


def validate(steps: list) -> None:
    """Enforce pairing, eligible signs, exit weighting and type counts."""
    if len(steps) != 64 or Counter(s["type"] for s in steps) != TYPES:
        raise ValueError("decision exposure")
    seen = Counter()
    for j, s in enumerate(steps, 33):
        x, y = s["examples"]
        kind = s["type"]
        if (
            s["step"] != j
            or (kind == "native") != (j % 2 == 1)
            or len(s["retain"]) != 280 * j // 96 - 280 * (j - 1) // 96
            or x["root"] != y["root"]
            or x["cell"].startswith("flip") == y["cell"].startswith("flip")
            or x.get("turn") != y.get("turn")
            or x.get("turn") != {"initial": 1, "continuation": 2}.get(kind)
        ):
            raise ValueError("slot drift")
        same = x["cell"].endswith("reworded") == y["cell"].endswith("reworded")
        if kind != "continuation" and (x["rejected"], y["rejected"]) not in [
            (None, None),
            (y["chosen"], x["chosen"]),
        ]:
            raise ValueError("reciprocity")
        if s["couple"] != bool(kind != "continuation" and x["rejected"] and same):
            raise ValueError("wrong coupling")
        for a in (x, y):
            if a["exit"] is not None and (
                kind != "continuation"
                or not a["rejected"]
                or a["exit"] in (a["chosen"], a["rejected"])
            ):
                raise ValueError("invalid exit")
            if a["alternate"] is not None:
                if (
                    kind != "native"
                    or not s["couple"]
                    or x["alternate"] is None
                    or y["alternate"] is None
                    or a["alternate"] == a["prompt"]
                ):
                    raise ValueError("invalid wording")
                seen["alternate"] += 1
            if a["exit"]:
                seen["exit"] += 1
            if a["rejected"]:
                seen["active"] += 1
            if a["source"] == "live" and a["exit"]:
                seen["live_exit"] += 1
            if s["couple"]:
                seen["coupled"] += 1
    if seen != Counter(active=122, alternate=48, exit=9, live_exit=7, coupled=92):
        raise ValueError(f"contrast inventory {seen}")


def encode(tok: Any, steps: list) -> tuple:
    """Render and identify every actual choice, extra negative and JS comparison."""
    import c2_pair_train as tr
    import c2_steer_train_pod as ts
    import c2_transfer_loss as tl

    validate(steps)
    pairs = []
    for s in steps:
        for a in s["examples"]:
            chosen, rejected, extra = [
                tr.visible(tok, a["prompt"], a[k]) if a[k] else None
                for k in ("chosen", "rejected", "exit")
            ]
            if any(z and (z[1] != chosen[1] or z[0] == chosen[0]) for z in (rejected, extra)):
                raise ValueError("contrast span")
            alt = (
                [tr.visible(tok, a["alternate"], a[k]) for k in ("chosen", "rejected")]
                if a["alternate"]
                else [None, None]
            )
            if alt[0] and (
                alt[0][1] != alt[1][1] or alt[0][0] == alt[1][0] or sum(alt[0][1]) != sum(chosen[1])
            ):
                raise ValueError("wording span")
            pairs.append((chosen, rejected, extra, *alt))
    retain = []
    for line in ts.RETAIN.read_text().splitlines():
        x = json.loads(line)
        ex = tl.render_masked(tok, x["prompt"], x["target"])
        if not ts.span_ok(ex) or len(ex["ids"]) > ts.MAX_TOKENS:
            raise ValueError("retain span")
        retain.append((ex["ids"], ex["mask"]))
    if len(retain) != 140:
        raise ValueError("retain count")
    return pairs, retain


def spans(pairs: list, retain: list) -> dict:
    """Bind all five candidate positions per example and the retain bank."""
    import c2_pair_train as tr

    main = tr.spans(([(a, b) for a, b, *_ in pairs], retain))

    def sig(z: tuple) -> list:
        return tr.spans(([], [z]))["retain"][0]

    return main | dict(extra=[[sig(z) if z else None for z in row[2:]] for row in pairs])
