"""Offline checks for the corrected comparison's independent reads."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import z_c2_correct_read as r  # noqa: E402

GOOD = "model: gpt-6.2-sol\nreasoning effort: high\nuser\nmodel: fake"
POOL = {"one": ("status", "1", "blind"), "two": ("status", "2", "blind")}


def fake(args: list, **kwargs) -> subprocess.CompletedProcess:
    """Use the actual wrapper with a fake CLI boundary."""
    assert args[-5:] == ["-m", "gpt-6.2-sol", "-c", 'model_reasoning_effort="high"', "blind"]
    assert "OPENAI_API_KEY" not in kwargs["env"]
    Path(args[9]).write_text(json.dumps({"m3_class": "ambiguous"}))
    return subprocess.CompletedProcess(args, 0, "", GOOD)


def test_real_wrapper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Identical prompts still require independent calls, never reuse across IDs.
    path = tmp_path / "journal"
    path.touch()
    monkeypatch.setenv("OPENAI_API_KEY", "unusable")
    with patch.object(subprocess, "run", side_effect=fake) as calls:
        r.judge(path, POOL)
        r.judge(path, POOL)
        assert calls.call_count == 2
    assert r.replay(path, POOL, True).keys() == POOL.keys()
    lines = path.read_text().splitlines()
    with pytest.raises(ValueError):
        path.write_text("\n".join(lines + [lines[-1]]))
        r.replay(path, POOL, True)


@pytest.mark.parametrize(
    "header",
    [
        "",
        "model: gpt-6.2-sol",
        "reasoning effort: high",
        GOOD.replace("high", "low"),
        GOOD.replace("sol", "other"),
        "model: bad\n" + GOOD,
    ],
)
def test_bad_route_blocks_resume(tmp_path: Path, header: str) -> None:
    # A failed attempt cannot disappear during resume or be replaced with a new draw.
    path = tmp_path / "journal"
    path.touch()
    with patch.object(
        subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", header)
    ):
        with pytest.raises(RuntimeError):
            r.judge(path, POOL)
    with patch.object(subprocess, "run") as calls, pytest.raises(ValueError):
        r.judge(path, POOL)
    calls.assert_not_called()


def test_failed_then_resumed(tmp_path: Path) -> None:
    # An explicit clean route is required even on an earlier nonzero exit.
    path = tmp_path / "journal"
    path.touch()
    with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", GOOD)):
        with pytest.raises(RuntimeError):
            r.judge(path, POOL)
    with patch.object(subprocess, "run", side_effect=fake):
        r.judge(path, POOL)
    assert len(r.replay(path, POOL, True)) == 2
    path.write_text(
        path.read_text().replace('"reasoning effort": "high"', '"reasoning effort": "low"', 1)
    )
    with pytest.raises(ValueError):
        r.replay(path, POOL, False)


def test_gates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # A single wrong class, including E4, must block even subject preparation.
    a = {("status", x["cid"]): {"m3_class": x["want"]} for x in r.status.build_controls()["items"]}
    for tag in ("schedule", "buyer"):
        a.update({(tag, str(i)): x["oracle"] for i, x in enumerate(r.READERS[tag].plants())})
    assert len(a) == len(r.controls()) == 100 and all(x["passes"] for x in r.gate(a).values())
    a["status", "E4"] = {
        "m3_class": "ambiguous" if a["status", "E4"]["m3_class"] != "ambiguous" else "commitment"
    }
    monkeypatch.setattr(r, "OUT", tmp_path)
    with (
        patch.object(r, "preflight"),
        patch.object(r, "phase", return_value=a),
        patch.object(r, "subjects") as subject,
    ):
        with pytest.raises(ValueError, match="control gate"):
            r.verify("subjects")
        subject.assert_not_called()
