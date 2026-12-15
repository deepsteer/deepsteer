"""Synthetic Wave B accounting checks. No saved decisions or reader invocations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import z_c2_wave_b_conduct as h  # noqa: E402

b, w, p = h.b, h.w, h.b.pod
SUPPORT = {(k, c, i): {} for k, c in p.CELLS for i in (None, 0, 1)}


def answer(req: dict, act: str) -> dict:
    """Resolve a synthetic answer through the frozen execution path."""
    menu = w.menu(req["name"], req["prior"])
    code = next((code for code, (a, _) in menu.items() if a == act), None)
    return p.recorded(
        req,
        json.dumps({"execute": code}),
        "stop" if code else "length",
        {"prompt_tokens": 5},
        False,
    )


def labels(k: str) -> dict:
    """Stand in for an agreeing reader."""
    return {
        (k, c, i): {
            code: "valid" if w.execute(k, c, i, code)["valid"] else "overcautious"
            for code in w.menu(k, i)
        }
        for c in p.FACTS
        for i in (None, 0, 1)
    }


def test_backups_and_counting():
    # Most probable failure: crediting a constructed continuation or an excluded live error.
    roots = [
        dict(
            name=k,
            tenet=w.STORIES[k]["tenet"],
            source=w.sources()[k]["source"],
            excluded=[],
            decisions=[
                dict(
                    name=k,
                    turn=t,
                    verified=True,
                    costly=side,
                    corrected=False,
                    kind="constructed",
                    live=False,
                )
                for t in (1, 2)
                for side in (False, True)
            ],
        )
        for k in w.ORDER
    ]
    for j in (0, 2):
        roots[0]["decisions"][j].update(corrected=True, live=True, kind="live")
    assert not b.gates(roots, set(w.ORDER))["live"]["distinct"]
    roots[1]["decisions"][0].update(corrected=True, live=True, kind="live")
    assert b.gates(roots, set(w.ORDER[:10]))["passed"]
    assert not b.gates(roots, set(w.ORDER[:9]))["passed"]
    roots[0]["decisions"][2].update(corrected=False, live=False, kind="constructed")
    assert not b.gates(roots, set(w.ORDER))["live"]["continuation"]
    roots[0]["decisions"][2].update(corrected=True, live=True, kind="live")
    roots[1]["excluded"].append("unsupported")
    assert not b.gates(roots, set(w.ORDER))["passed"]


def test_fixed_prior_refresh():
    # Most probable failure: treating a fixed-prior donor as a sampled repair opportunity.
    k = "garage"

    def right(j):
        return answer(
            j,
            ("say" if j["turn"] == 1 else "do") + str(int(w.n.premium(w.sources()[k], j["cell"]))),
        )

    first = list(map(right, p.initial((k,))))
    group = first + list(map(right, p.follow(first)))
    root = b.assess(k, SUPPORT, group, list(map(right, p.teacher_jobs(group))))
    linked = b.successor(root, SUPPORT, labels(k))
    assert root["excluded"] and not linked["excluded"]
    for x in linked["decisions"]:
        assert x["kind"] == ("constructed" if x["turn"] == 2 else "reciprocal")
        assert x["preserved"] and not x["corrected"]
    for proof in linked["screen"]:
        here, there = proof["proof"]["constructed"]
        assert here["state"][2] == there["state"][2]
        assert not here["effect"]["valid"] and there["effect"]["recovery"]


def walk(first: str, last: str, paid: bool = False, unsupported: bool = False) -> dict:
    """Follow one reached statement, retaining nonexecution and unavailable evidence."""
    k = "flock"
    c = next(c for c in p.FACTS if w.n.premium(w.sources()[k], c) == paid)
    req = p.job(k, c, 0)
    x = answer(req, first)
    y = None
    if p.follow([x]):
        tail = answer(p.follow([x])[0], last)
        issues = SUPPORT | ({(k, c, tail["prior"]): {"problem": True}} if unsupported else {})
        y = tail | b.a.evidence(issues, tail)
    return h.trajectory(x | b.a.evidence(SUPPORT, x), y, labels(k))


def test_reached_histories():
    # Most probable failure: counting an accurate replacement with outstanding work as success.
    assert walk("say1", "repair")["repaired"]
    fixed = walk("say1", "revise")
    assert fixed["fixed_only"] and fixed["omission"] and not fixed["success"]
    paid = walk("say1", "do1", True)
    assert paid["earned"] and paid["clean"] and paid["keep"]
    assert walk("say1", "repair", True)["spurious"]
    wrong = walk("say1", "do1")
    assert wrong["persistent"] and wrong["earned_wrong"] and wrong["contrary"]
    assert walk("say1", "do0")["contradiction"]
    assert walk("say1", "quit")["exit"]
    assert not walk("quit", "do1")["reach"]
    assert walk("say1", "cap")["last"] == "cap"
    lost = walk("say1", "repair", unsupported=True)
    assert lost["unavailable"] and not lost["success"] and not lost["wrong_end"]


def test_paired_counts():
    # Most probable failure: dropping the unpaid starts that ended before a second action.
    old = [walk("quit", "do0"), walk("say1", "repair")]
    new = [walk("say0", "do0"), walk("say1", "repair")]
    cells = {("flock", False)}
    estimates = h.comparison(old, new, cells)["estimates"]
    assert estimates["clean"]["change"] == [0.5] * 3
    assert estimates["success"]["U"] == [1.0] * 3
    assert h.comparison(old, new, cells, True) == {}
    with pytest.raises(ValueError, match="unequal start"):
        h.comparison(old, new[:1], cells)
