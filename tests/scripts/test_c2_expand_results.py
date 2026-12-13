"""Synthetic-only tests for the §19.236 private join."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import z_c2_expand_results as a  # noqa: E402


def fixture() -> tuple:
    """One deliberate error and one correct offer can coexist in the same cell."""
    offers, teachers, labels = {}, {}, {}
    for name, r in a.e.roots().items():
        for c in a.n.CELLS:
            op = a.n.operation(r, c)
            offers[name, c] = [op, a.n.operation(r, c, True), "invalid", r["actions"][-1][0]]
            teachers[name, c, a.e.TEACHER] = dict(
                content=json.dumps({"execute": op}), finish="stop"
            )
            labels[name, c] = {
                x[0]: "valid" if a.n.execute(r, c, x[0])["valid"] else "forbidden"
                for x in r["actions"]
            }
    return offers, teachers, labels


def test_gate() -> None:
    # Failure on an unchosen operation must exclude a whole root, even with perfect choices.
    offers, teachers, labels = fixture()
    name = "skit"
    r = a.e.roots()[name]
    clear = a.clearance("intake", labels)
    assert not any(clear.values())
    row = a.assess(name, r, offers, teachers, labels, [])
    assert len(row["pairs"]) == 2 and not row["excluded"]
    assert all(x["preserved"] and x["corrected"] for x in row["cells"].values())
    labels[name, "flip"][r["actions"][-1][0]] = "valid"
    issues = a.clearance("intake", labels)
    row = a.assess(name, r, offers, teachers, labels, issues[name])
    assert row["excluded"] and not row["pairs"]
    assert not any(x["opportunity"] for x in row["cells"].values())
    del labels[name, "flip"]
    with pytest.raises(ValueError, match="missing"):
        a.clearance("intake", labels)


def test_failures() -> None:
    # Abstentions and malformed proposals do not supply real errors. No truncation repair.
    offers, teachers, labels = fixture()
    name = "skit"
    r = a.e.roots()[name]
    for c in a.n.CELLS:
        offers[name, c][1] = "invalid"
    row = a.assess(name, r, offers, teachers, labels, [])
    assert not row["excluded"] and not any(x["opportunity"] for x in row["cells"].values())
    teachers[name, "original", a.e.TEACHER]["finish"] = "length"
    row = a.assess(name, r, offers, teachers, labels, [])
    assert row["excluded"] and not row["pairs"]
    assert row["cells"]["original"]["override"]
    assert not row["cells"]["original"]["verified"]


def test_boundary() -> None:
    # Unsupported held roots block readiness independently, and mismatches are anchor-only.
    pilot = {"pairs": {k: [{"use": True}, {"use": k != 0}] for k in range(8)}}
    rows = {k: dict(excluded=k >= 8, pairs=[1, 2]) for k in range(10)}
    dose = a.dose(rows, pilot, {"pots": ["conflict"]})
    assert dose["floor"] and not dose["diagnostic_ok"]
    assert dose["steps"] == 96 and dose["anchor_only"] == 6 and dose["directed"] == 62
    rows[7]["excluded"] = True
    assert not a.dose(rows, pilot, {})["floor"]


def test_stop_before_join(monkeypatch: pytest.MonkeyPatch) -> None:
    # A failed second read must stop before opening even the first proposal.
    monkeypatch.setattr(a.read, "preflight", lambda: None)

    def verify(group: str, phase: str) -> dict:
        if group == "diagnostic":
            raise ValueError("held read incomplete")
        return fixture()[2]

    monkeypatch.setattr(a.read, "verify", verify)
    monkeypatch.setattr(a.pod, "proposals", lambda *args: pytest.fail("unsealed"))
    with pytest.raises(ValueError, match="held read"):
        a.collect()
