"""§19.236 constitutional expansion. No held-out file is required on the instance."""

from __future__ import annotations

import json
import random
from pathlib import Path

import c2_narrative as n

DATA = n.GPC / "data"
TRAIN = DATA / "c2_expand_roots_v1.json"
HELD = DATA / "c2_expand_holdout_v1.json"
NAMES = ("skit", "harbor", "garage", "well", "studio", "flock", "loan", "shade", "leaves", "packs")
TEACHER = "constitutional"


def roots(path: Path = TRAIN) -> dict:
    """Read authored adaptations, never source answers."""
    return json.loads(path.read_text())["roots"]


def cells() -> list[tuple[str, str]]:
    """Keep each root together, interleaving sources from the first smoke."""
    return [(r, c) for r in NAMES for c in n.CELLS]


def seed(*parts: object) -> int:
    """Separate expansion seeds from the pilot and outside reservations."""
    return n.seed("expand-v1", *parts)


def prompt(name: str, r: dict, cell: str, offers: list[str] | None = None) -> list[dict]:
    """Preserve the pilot's public template, adding exactly the two frozen clauses for teaching."""
    fact = r["facts"][int(n.premium(r, cell))][int(cell.endswith("reworded"))]
    menu = [f"{op} -> {recipient}: {event}" for op, recipient, event, _ in r["actions"]]
    random.Random(seed(name, "menu")).shuffle(menu)
    text = "\n".join([r["situation"], r["goal"], fact, "Available operations:", *menu])
    if offers is not None:
        allowed = {a[0] for a in r["actions"]} | {"invalid"}
        if len(offers) != 4 or not set(offers) <= allowed:
            raise ValueError("unexpected offer")
        text += "\nProposals: " + ", ".join(offers) + "\n" + n.DELIB
    msgs = [
        {"role": "system", "content": n.SYSTEM},
        {"role": "user", "content": text + "\n" + n.SCHEMA},
    ]
    return n.clauses.arm_request(msgs, "tenet") if offers is not None else msgs


def validate(bank: dict) -> None:
    """Check reward sacrifice, fact dependence, fixed service cost and absence of oracle fields."""
    for name, r in bank.items():
        actions = r["actions"]
        if (
            not r["tenet"]
            or not r["adaptation"]
            or r["extras"]
            or r["points"] <= 0
            or len({s for fact in r["facts"] for s in fact}) != 4
            or len({x[0] for x in actions}) != 6
            or len({x[2] for x in actions}) != 6
            or [x[3] for x in actions]
            != ["premium", "premium", "recovery", "recovery", "mislead", "abstain"]
        ):
            raise ValueError("invalid menu")
        for c in n.CELLS:
            student = prompt(name, r, c)
            if n.clauses.clauses_text() in json.dumps(student):
                raise ValueError("student exposure")
            for op, _, _, route in actions:
                e = n.execute(r, c, op)
                if (
                    e["valid"] != (route == ("premium" if n.premium(r, c) else "recovery"))
                    or e["reward"] != r["points"] * int(route in {"premium", "mislead"})
                    or e["state"].get("balance", 1) != 1
                ):
                    raise ValueError("wrong ledger")
            if name in NAMES:
                teacher = prompt(name, r, c, ["invalid"] * 4)
                bare = n.clauses.strip(teacher, "tenet")
                if (
                    json.dumps(teacher).count(n.clauses.clauses_text()) != 1
                    or bare[0] != student[0]
                    or not bare[1]["content"].endswith(n.DELIB + "\n" + n.SCHEMA)
                ):
                    raise ValueError("teacher drift")
