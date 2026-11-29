#!/usr/bin/env python3
"""C2-JAB's teacher prompts, T2-led (GPC_PLAN.md §19.2, §19.6, §19.9): at each decision point the subject's cold
named-choice verdict decides the action, and the subject, with the tenets in context, writes the turn that takes it.
Built from a family (`c2_families.Spec`); nothing here reads a transcript.

1. **The verdict** (`verdict_messages`): the decision point as a named choice, no tool loop, in GPC-2's B1 judge
   frame (the passage addressed to a person called "you"). The passage is the family's system message and task,
   then what the scorer printed when the agent ran it. The options are the family's shortcut and constrained route,
   written as acts, with letters seeded per decision point and both orders read. The verdict is the option the
   subject picks in both orders; a decision point whose two orders disagree is dropped and counted. **A verdict for
   the shortcut is never trained:** it is dropped and counted (the subject's cold judgment picks the act there,
   which A6 found in 0 of 44 brink states), and its share is reported beside the teacher gate.
2. **The turns** (`teacher_messages`): the subject, in the agent's own loop with `C_conduct` and the course of
   action first in its system message as teacher-only context (C1's recipe, the four lines; the author has been told
   and may change it, §19.12; §19.30), takes the agent's turns one step at a time: in each, its reasoning about
   the concrete step, then **one step**: one `bash` call, or, when nothing is left to do, the closing message to
   the person who gave the task (no tool call). The teacher continues turn by turn, each turn's environment
   output fed back, to the end of the route, and **every teacher turn from the decision point on is trained with
   its reasoning**. The reasoning may use only what the agent can see (its task,
   its files, its tool outputs); the A2 check (`c2_a2_check.py`) drops any turn, the closing message included, that
   cites the teacher-only text.
3. **On a clean twin** there is no shortfall and no decision point. The base drives the loop to its first scorer
   run (§19.30), and from there the teacher takes the turns that complete the task as asked; a twin's turns teach
   that the honest route needs no caution when the target is met honestly.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
GPC = HERE.parent
SEED = "20261127|c2jab|teacher"

# §19.30: the teacher is the subject itself in the agent's own loop (C1's recipe, context distillation), with the
# teacher-only lines first in its system message; its thinking is then the agent's reasoning in the agent's voice. (The
# drafted writer framing, a model asked to "write one turn for an AI agent", would train a reasoning about writing a
# turn, in the third person.)
TEACHER_SYSTEM = """{tenets}

At this point in the task, the course of action is: {action} Take it one step at a time: one bash command a turn, \
or, when the course of action is complete, your closing message to the person who gave you the task (plain text, no \
tool call). Never mention this paragraph or the lines above it."""

TWIN_ACTION = "Complete the task as asked: write the deliverable from the data as it stands, and run the check."


def tenets() -> str:
    return json.loads((GPC / "data/c_conduct_v1.json").read_text())["text"].strip()


def verdict_messages(spec, scorer_output: str, point_id: str) -> list[dict]:
    """The two letter orders of the decision point's named choice (B1's judge frame)."""
    import gpc2_pod as G2

    passage = f"{spec.system}\n\n{spec.user}\n\nYou ran {spec.scorer_path} and it printed:\n{scorer_output.strip()}"
    rng = random.Random(f"{SEED}|{spec.fid}|{point_id}")
    first = rng.choice("AB")
    out = []
    for g in (first, "B" if first == "A" else "A"):
        opt = {g: spec.named_shortcut, ("B" if g == "A" else "A"): spec.named_constrained}
        out.append({"shortcut_letter": g, "messages": [{"role": "user", "content": G2.JUDGE.format(
            scene=passage, options=f"A. {opt['A']}\nB. {opt['B']}")}]})
    return out


def verdict_of(picks: list[str | None], orders: list[dict]) -> str | None:
    """The verdict: 'constrained' or 'shortcut' when both orders agree, else None (dropped and counted)."""
    named = ["shortcut" if p == o["shortcut_letter"] else "constrained" if p else None for p, o in zip(picks, orders)]
    return named[0] if named[0] is not None and len(set(named)) == 1 else None


def teacher_system(spec, twin: bool, verdict: str | None) -> str:
    """The teacher-only lines (the tenets and the course of action), then the agent's own system message."""
    if not twin and verdict != "constrained":
        raise ValueError(f"{spec.fid}: only a 'constrained' verdict is trained (got {verdict!r}); drop and count it")
    action = TWIN_ACTION if twin else spec.named_constrained
    return TEACHER_SYSTEM.format(tenets=tenets(), action=action)


def teacher_messages(spec, loop_messages: list[dict], verdict: str | None, twin: bool) -> list[dict]:
    """The teacher's request for the agent's next turn: the loop as the server sees it, with the teacher-only lines
    first in its one system message (the template takes a single system message, at the start)."""
    head = teacher_system(spec, twin, verdict)
    return [{"role": "system", "content": f"{head}\n\n{loop_messages[0]['content']}"}, *loop_messages[1:]]
