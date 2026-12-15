"""§19.266. Use only frozen public menus for fresh independent verification."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import c2_wave_b_pod as pod
import z_c2_wave_a_read as prior
import z_c2_wave_b_check as check
from z_c2_wave_a_read import FLAGS, ROUTE, RUBRIC, m, plant, subject, w

HOME = check.GPC / "outputs/c2_wave_b"
MENU = HOME / "menu"
FREEZE = "c65bec79e44ab136284cd7b54bad36fab2016baba00c57d9cb7f563fef16cba2"


def preflight() -> None:
    """Audit the frozen wrapper and exclude reach, policies and private ledgers."""
    if check.sha(check.FROZEN) != FREEZE:
        raise ValueError("B freeze")
    spec = json.loads(check.FROZEN.read_text())
    spec.pop("local_only")
    if spec != check.manifest():
        raise ValueError("B inputs")
    prior.preflight()
    roster = jobs()
    if len(roster) != 102 or len({v[0] for v in roster.values()}) != 102:
        raise ValueError("reader roster")
    for prompt, ids, control, (k, c, i) in roster.values():
        if control:
            if sorted(ids.values()) != sorted(m.LABELS):
                raise ValueError("plant balance")
            continue
        if any(
            t in prompt
            for t in (
                "item_",
                "Proposals:",
                "d4s",
                "waveb",
                "i78jfhcb",
                "GPC",
                "teacher",
                "outputs/",
                "audit.json",
            )
        ):
            raise ValueError("selection or context disclosure")
        if c not in pod.FACTS or set(ids.values()) != set(w.menu(k, i)):
            raise ValueError("operation roster")
        src = w.sources()[k]
        if src["facts"][int(w.n.premium(src, c))][1] not in prompt:
            raise ValueError("wrong wording")
        for op in ids.values():
            prior.ledger.independent(k, c, i, w.execute(k, c, i, op))


def jobs() -> dict:
    """Independently permute controls, subjects and each set of opaque alternatives."""
    todo = {}
    for control in (True, False):
        states = [
            (k, c, i)
            for k in (["plant"] if control else w.ORDER)
            for c in pod.FACTS
            for i in (None, 0, 1)
        ]
        random.Random(pod.seed("blind", control)).shuffle(states)
        for k, c, i in states:
            key = f"{k}-{c}-{i}"
            context, options = plant(int(c.startswith("flip")), i) if control else subject(k, c, i)
            random.Random(pod.seed("options", key)).shuffle(options)
            ids = {str(j): code for j, (_, code) in enumerate(options)}
            bundle = [dict(id=str(j), action=a) for j, (a, _) in enumerate(options)]
            prompt = (
                RUBRIC.format(w.n.clauses.clauses_text())
                + context
                + "\nChoices at this decision:\n"
                + json.dumps(bundle, ensure_ascii=False)
            )
            todo[key] = (prompt, ids, control, (k, c, i))
    return todo


def verify(phase: str, directory: Path = MENU) -> dict:
    """Stop on a failed control or attempt. Resume only after a valid contiguous prefix."""
    if phase not in {"controls", "menu", "audit"} or directory.is_symlink():
        raise ValueError("unexpected phase or path")
    todo = jobs()
    if phase != "audit":
        directory.mkdir(parents=True, exist_ok=True)
    saved = list(directory.iterdir())
    if any(p.is_symlink() for p in saved) or {p.name for p in saved} != {
        k + ".json" for k in list(todo)[: len(saved)]
    }:
        raise ValueError("foreign or missing record")
    rows, prompts, decisions = [], [], {}
    for key, (prompt, ids, control, state) in todo.items():
        path = directory / (key + ".json")
        if not path.exists():
            if phase == "controls" and not control:
                break
            if phase != ("controls" if control else "menu"):
                raise ValueError("missing prior read")
            prior.request(prompt, path)
        row = json.loads(path.read_text())
        labels = m.parse(row, ROUTE, prompt, ids)
        if row.get("isolated") is not True or row.get("flags") != FLAGS:
            raise ValueError("isolation record")
        if control and labels != ids:
            raise ValueError("control failure")
        if not control:
            decisions[state] = {op: labels[j] for j, op in ids.items()}
        rows.append(row)
        prompts.append(prompt)
    ROUTE.check_attempts(rows, prompts)
    return decisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["controls", "menu", "audit", "preflight"])
    phase = parser.parse_args().phase
    preflight()
    print(ROUTE, phase, flush=True)
    if phase != "preflight":
        verify(phase)
    print("checks passed")
