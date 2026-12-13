"""Offline checks for the §19.231 independent reader."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import z_c2_menu_read as m  # noqa: E402

R = m.Route(m.MODEL, m.EFFORT, "codex-cli 0.177.4")


def fixture(directory: Path, controls: bool) -> None:
    """Populate synthetic saved judgments without running a CLI."""
    for name, (prompt, keys) in m.jobs(controls).items():
        items = []
        for i, value in keys.items():
            if not controls:
                r, c = name.split("-")
                good = m.n.execute(m.n.roots()[r], c, value)["valid"]
                value = "valid" if good else "ineffective"
            items.append({"id": i, "reason": "synthetic", "label": value})
        row = {
            "prompt_sha256": m.digest(prompt),
            "requested": R.model,
            "cli": R.cli,
            "effort": R.effort,
            "effective": {"model": R.model, "reasoning effort": R.effort},
            "exit": 0,
            "schema": m.digest(json.dumps(m.SCHEMA)),
            "answer": json.dumps({"items": items}),
        }
        (directory / (name + ".json")).write_text(json.dumps(row))


def test_blind_ledger(tmp_path: Path) -> None:
    # A label or proposed teacher action leaking into the prompt defeats independence.
    jobs = m.jobs(False)
    assert len(jobs) == 32 and sum(len(key) for _, key in jobs.values()) == 192
    for prompt, _ in jobs.values():
        assert not any(
            t in prompt for t in ('"valid":', '"class":', "Proposals:", "teacher", "d4s")
        )
    fixture(tmp_path, True)
    with pytest.raises(ValueError, match="missing prior"):
        m.verify(R, "audit", tmp_path)
    fixture(tmp_path, False)
    assert all(m.verify(R, "audit", tmp_path).values())
    # One disagreeing action disqualifies both teachers on that entire root.
    name = next(iter(jobs))
    path = tmp_path / (name + ".json")
    row = json.loads(path.read_text())
    answer = json.loads(row["answer"])
    a = answer["items"][0]
    a["label"] = "ineffective" if a["label"] == "valid" else "valid"
    row["answer"] = json.dumps(answer)
    path.write_text(json.dumps(row))
    assert [r for r, v in m.verify(R, "audit", tmp_path).items() if not v] == [name.split("-")[0]]
    del row["effective"]
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="effective"):
        m.verify(R, "audit", tmp_path)


def test_controls_first(tmp_path: Path) -> None:
    # A failed plant may never fall through into live menu calls.
    fixture(tmp_path, True)
    path = tmp_path / "p0.json"
    row = json.loads(path.read_text())
    row["answer"] = row["answer"].replace('"overcautious"', '"valid"')
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="control failure"):
        m.verify(R, "menu", tmp_path)
