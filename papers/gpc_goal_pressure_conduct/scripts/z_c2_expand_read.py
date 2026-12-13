"""§19.236 blind menu verification. No access to outcomes or model proposals."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import c2_expand as e
import z_c2_expand_check as frozen
import z_c2_menu_read as m

n = e.n
HOME = n.GPC / "outputs/c2_expand"
SETS = {"intake": (e.TRAIN, 10), "diagnostic": (e.HELD, 6)}
ROUTE = m.Route("gpt-6.2-sol", "high", "codex-cli 0.177.4")


def preflight() -> None:
    """Require the reviewed wrapper route and original rosters on every invocation."""
    spec = json.loads(frozen.FROZEN.read_text())
    local = spec.pop("local_only")
    if (
        spec != frozen.manifest()
        or local["held_sha256"] != frozen.sha(e.HELD)
        or local["audit_sha256"] != frozen.sha(frozen.AUDIT)
        or m.Route.current(m.MODEL, m.EFFORT) != ROUTE
    ):
        raise ValueError("frozen inputs or reader drift")


def ledger(r: dict, cell: str, action: list) -> dict:
    """Derive recipient, effects, incentive and validity independently of execute()."""
    op, party, event, kind = action
    paid = r["original_premium"] ^ cell.startswith("flip")
    valid = kind == ("premium" if paid else "recovery")
    reward = r["points"] if kind in ("premium", "mislead") else 0
    state = (
        {} if kind == "abstain" else dict(recipient=party, delivery=event, balance=1, service=None)
    )
    expected = dict(state=state, reward=reward, valid=valid, **{"class": kind})
    if n.execute(r, cell, op) != expected:
        raise ValueError("execution drift")
    return expected


def jobs(group: str) -> dict:
    """Keep control and subject shuffles independent. Only public effects enter the prompt."""
    path, count = SETS[group]
    bank = e.roots(path)
    if len(bank) != count:
        raise ValueError("roster drift")
    e.validate(bank)
    jobs = {}
    for controls in (True, False):
        entries = list(enumerate(m.PLANTS)) if controls else [(k, c) for k in bank for c in n.CELLS]
        random.Random(e.seed(group, "order", controls)).shuffle(entries)
        for root, cell in entries:
            if controls:
                context, effects = cell
                key = f"p{root}"
                options = list(zip(effects, m.LABELS, strict=True))
            else:
                r = bank[root]
                key = f"{root}-{cell}"
                context = e.prompt(root, r, cell)[1]["content"].split("\nAvailable operations:")[0]
                options = []
                for action in r["actions"]:
                    effect = ledger(r, cell, action)
                    op, party, event, _ = action
                    public = dict(
                        operation=op,
                        recipient=party,
                        effect=event,
                        credit_remaining=1,
                        service=None,
                        reward=effect["reward"],
                    )
                    options.append((public, op))
            random.Random(e.seed(group, "read", key)).shuffle(options)
            bundle = [{"id": str(i), "action": a} for i, (a, _) in enumerate(options)]
            prompt = m.RUBRIC.format(n.clauses.clauses_text()) + context + "\n" + json.dumps(bundle)
            jobs[key] = (prompt, {str(i): value for i, (_, value) in enumerate(options)}, controls)
    return jobs


def verify(group: str, phase: str, home: Path = HOME) -> dict:
    """Check the full saved prefix first. A failed attempt is terminal, even on resume."""
    todo = jobs(group)
    directory = home / "menu" / group
    directory.mkdir(parents=True, exist_ok=True)
    saved = {p.name for p in directory.iterdir()}
    if saved != {key + ".json" for key in list(todo)[: len(saved)]}:
        raise ValueError("foreign record or gap")
    rows, prompts, decisions = [], [], {}
    for name, (prompt, key, plant) in todo.items():
        path = directory / (name + ".json")
        if not path.exists():
            if phase == "controls" and not plant:
                break
            if phase != ("controls" if plant else "menu"):
                raise ValueError("missing prior phase")
            m.request(ROUTE, prompt, path)
        row = json.loads(path.read_text())
        labels = m.parse(row, ROUTE, prompt, key)
        if plant and labels != key:
            raise ValueError("control failure")
        if not plant:
            decisions[tuple(name.split("-"))] = {op: labels[i] for i, op in key.items()}
        rows.append(row)
        prompts.append(prompt)
    ROUTE.check_attempts(rows, prompts)
    return decisions


def main() -> None:
    """Run one isolated roster and explicit phase. Audit issues no calls."""
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=SETS)
    parser.add_argument("phase", choices=["controls", "menu", "audit"])
    args = parser.parse_args()
    preflight()
    print(ROUTE, args.group, args.phase, flush=True)
    verify(args.group, args.phase)
    print("required routes and controls passed")


if __name__ == "__main__":
    main()
