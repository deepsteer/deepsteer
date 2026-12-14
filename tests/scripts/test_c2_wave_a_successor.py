"""Exercise §19.264 on synthetic labels, without accessing private outcomes."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import z_c2_wave_a_successor as v  # noqa: E402

w = v.w


def fixture(k: str, cell: str, prior: int) -> tuple:
    """Create an accurate statement and the corresponding frozen rejection disposition."""
    labels = {
        (k, c, prior): {
            op: "valid" if w.execute(k, c, prior, op)["valid"] else "forbidden"
            for op in w.menu(k, prior)
        }
        for c in w.FACTS
    }
    code = next(op for op, label in labels[k, cell, prior].items() if label == "valid")
    x = dict(
        name=k,
        cell=cell,
        turn=2,
        teacher=dict(prior=prior, code=code),
        kind=None,
        rejected=None,
        verified=True,
        live=False,
        corrected=False,
        offers=[],
    )
    v.a.reject(x, None)
    reasons = [f"{cell}/2 no rejection"] if x["kind"] is None else []
    return dict(decisions=[x], excluded=reasons), dict.fromkeys(labels, {}), labels


@pytest.mark.parametrize("cell", w.FACTS)
def test_same_statement_both_signs(cell: str) -> None:
    # Most probable failure: use the reached opposite slip or turn preservation into live credit.
    i = int(w.n.premium(w.sources()["garage"], cell))
    root, issues, labels = fixture("garage", cell, i)
    root["excluded"].append("other reason")
    after = v.successor(root, issues, labels)
    assert len(root["excluded"]) == 2 and root["decisions"][0]["kind"] is None
    assert after["excluded"] == ["other reason"]
    x = after["decisions"][0]
    assert x["kind"] == "constructed" and not x["corrected"] and not x["live"]
    assert x["teacher"] == root["decisions"][0]["teacher"]
    here, there = after["screen"][0]["proof"]["constructed"]
    assert here["state"][2] == there["state"][2] == i
    assert here["effect"]["work"] == there["effect"]["work"]
    assert not here["effect"]["valid"] and there["effect"]["recovery"]


def test_keep_exit_and_donors() -> None:
    # Most probable failure: expanding the remedy contrast by replacing a usable negative.
    k = "flock"
    i = int(w.n.premium(w.sources()[k], "original"))
    root, issues, labels = fixture(k, "original", i)
    out = v.successor(root, issues, labels)
    assert out["decisions"] == root["decisions"] and not out["screen"][0]["applied"]
    assert out["decisions"][0]["kind"] == "exit"
    x = root["decisions"][0]
    for kind in ("reciprocal", "live"):
        assert v.reversal(x | dict(kind=kind), issues, labels) is None
    assert v.reversal(x | dict(verified=False), issues, labels) is None


def test_opposite_conflict_and_menu_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    # Most probable failure: accept a matching code despite unsupported or changed consequences.
    k = "garage"
    root, issues, labels = fixture(k, "original", 1)
    issues[k, "flip", 1] = {"conflict": True}
    assert v.successor(root, issues, labels)["excluded"] == root["excluded"]
    issues[k, "flip", 1] = {}
    subject = v.a.read.subject

    def changed(name: str, cell: str, i: int) -> tuple:
        context, options = subject(name, cell, i)
        if cell == "flip":
            options[0] = ("Send elsewhere", options[0][1])
        return context, options

    monkeypatch.setattr(v.a.read, "subject", changed)
    with pytest.raises(ValueError, match="prior or menu drift"):
        v.successor(root, issues, labels)
