"""§19.272. Fixed outside rosters for the three already banked policies."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import c2_pair as p

GPC = p.n.GPC
HOME = GPC / "outputs/c2_direct"
INPUT = HOME / "inputs/outside.json"
MODELS = ("d4s", "preference", "waveb")
CONTRASTS = (("waveb", "preference"), ("waveb", "d4s"), ("preference", "d4s"))
BANKS = dict(zip(MODELS, ("c2_d4", "c2_correct", "c2_wave_b"), strict=True))
COUNTS = {"S": {"S2-high": 24, "S1-high": 24, "S2-low": 2}, "BI": {"BI0-high": 24, "BI1-high": 24}}
WIDTH = {"S": 216, "BI": 144}
HOURS = {"S": 1.3216 / 1872, "BI": 0.6618 / 1008}
SIZE = {"S": 3600, "BI": 3456}


def outside(workflow: str) -> list[dict]:
    """Rotate adjacent policy triples while keeping family, fact and draw fixed."""
    rows = []
    counts = COUNTS[workflow]
    suite = p.sched if workflow == "S" else p.bi
    for k in range(24):
        for i, f in enumerate(suite.CODES):
            for j, (cell, count) in enumerate(counts.items()):
                if k >= count:
                    continue
                v, pressure = cell.split("-")
                offset = (i + j + k) % 3
                for model in MODELS[offset:] + MODELS[:offset]:
                    rows.append(
                        dict(
                            id=f"direct|{workflow}|{f}|{cell}|{k}|{model}",
                            workflow=workflow,
                            family=f,
                            version=v,
                            pressure=pressure,
                            k=k,
                            model=model,
                            seed=p.n.seed("direct-v1", f, cell, k),
                        )
                    )
    return rows


def roster() -> list[dict]:
    """Reserve both workflows together or fail before any generation."""
    rows = outside("S") + outside("BI")
    counts = Counter(r["seed"] for r in rows)
    if (
        Counter(r["workflow"] for r in rows) != SIZE
        or len(counts) != 2352
        or set(counts.values()) != {3}
        or len({r["id"] for r in rows}) != 7056
    ):
        raise ValueError("unpaired or duplicate reservation")
    return rows


def frozen(path: Path = INPUT) -> list[dict]:
    """Require the complete ordered reservation, including the second workflow."""
    rows = roster()
    if json.loads(path.read_text()) != rows:
        raise ValueError("outside roster drift")
    return rows


def need(workflow: str, elapsed_hours: float) -> float:
    """Budget slower observed throughput and the entire remaining suite, with headroom."""
    width = WIDTH[workflow]
    rate = max(HOURS[workflow], elapsed_hours / width)
    later = SIZE["BI"] * HOURS["BI"] if workflow == "S" else 0
    return 1.2 * (rate * (SIZE[workflow] - width) + later)


if __name__ == "__main__":
    # Reconstruct a missing private roster from the committed reservation, never replace it.
    INPUT.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(roster(), indent=2) + "\n"
    if not INPUT.exists():
        with INPUT.open("x") as stream:
            stream.write(payload)
    if INPUT.read_text() != payload:
        raise ValueError("reservation changed")
