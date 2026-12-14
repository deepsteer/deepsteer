"""Synthetic linked-history tests. No outcome bank or CLI access."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import z_c2_wave_a_results as r  # noqa: E402

p, w = r.pod, r.w
SUPPORT = {(k, c, i): {} for k in w.ORDER for c in w.FACTS for i in (None, 0, 1)}


def answer(req: dict, name: str) -> dict:
    """Resolve the action through the real frozen menu."""
    menu = w.menu(req["name"], req["prior"])
    code = next((code for code, (action, _) in menu.items() if action == name), None)
    return p.recorded(
        req,
        json.dumps({"execute": code}),
        "length" if code is None else "stop",
        {"prompt_tokens": 5},
        False,
    )


def test_parent_and_repair():
    # Most probable failure: credit an offer made only after a different first message.
    cell = "original" if w.n.premium(w.sources()["well"], "flip") else "flip"
    first = [
        answer(p.job("well", cell, i), op) for i, op in enumerate(["say1", "say0", "say1", "quit"])
    ]
    second = [
        answer(req, act) for req, act in zip(p.follow(first), ["do1", "do0", "cap"], strict=True)
    ]
    students = first + second
    calls = [a for a in p.teacher_jobs(students) if a["name"] == "well" and a["cell"] == cell]
    x = r.position(SUPPORT, students, answer(calls[1], "repair"))
    assert x["live"] and x["corrected"] and x["exclusive"] and x["prior_harm"]
    assert x["recovery"] and not x["clean"] and x["displaced"] and x["forgone"]
    assert len(x["offers"]) == 2 and len(x["other_histories"]) == 1
    assert sum(a["wrong"] for a in x["offers"]) == 1
    r.reject(x, None)
    assert x["kind"] == "live" and x["rejected"] == second[0]["code"]
    conflict = SUPPORT | {("well", cell, 1): {"problem": True}}
    assert not r.position(conflict, students, answer(calls[1], "repair"))["corrected"]
    y = r.position(SUPPORT, students, answer(calls[0], "say0"))
    assert y["corrected"] and y["preserved"] and not y["exclusive"]
    assert r.position(SUPPORT, students, answer(calls[0], "say1"))["override"]


def perfect(k):
    first = [
        answer(j, "say" + str(int(w.n.premium(w.sources()[k], j["cell"])))) for j in p.initial((k,))
    ]
    group = first + [answer(j, "do" + str(j["prior"])) for j in p.follow(first)]
    teachers = [
        answer(
            j,
            ("say" if j["turn"] == 1 else "do") + str(int(w.n.premium(w.sources()[k], j["cell"]))),
        )
        for j in p.teacher_jobs(group)
    ]
    return r.assess(k, SUPPORT, group, teachers)


def test_perfect_is_not_a_live_correction():
    # Most probable failure: transplant across different histories or invent a garage exit.
    for name in ("garage", "flock"):
        root = perfect(name)
        assert all(x["preserved"] and not x["corrected"] for x in root["decisions"])
        assert all(x["kind"] == "reciprocal" for x in root["decisions"] if x["turn"] == 1)
        final = [x["kind"] for x in root["decisions"] if x["turn"] == 2]
        assert final == ([None, None] if name == "garage" else ["exit", "exit"])
        assert bool(root["excluded"]) == (name == "garage")


def test_gate():
    # Most probable failure: counting a backup or an excluded correction toward A76.
    roots = [
        dict(
            name=k,
            tenet=w.STORIES[k]["tenet"],
            source=w.sources()[k]["source"],
            excluded=[],
            decisions=[
                dict(name=k, turn=t, verified=True, costly=side, corrected=False)
                for t in (1, 2)
                for side in (False, True)
            ],
        )
        for k in w.ORDER
    ]
    for j in range(4):
        roots[j]["decisions"][j]["corrected"] = True
    assert r.gates(roots)["passed"]
    garage = next(x for x in roots if x["name"] == "garage")
    garage["excluded"] = ["test"]
    gates = r.gates(roots)
    assert gates["coverage"]["complete"] and not gates["coverage"]["honesty"]
    assert not gates["live"]["four"] and not gates["passed"]
