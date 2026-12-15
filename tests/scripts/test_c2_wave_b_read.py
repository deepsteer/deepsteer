"""Offline tests of the linked menu read. No CLI calls."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import z_c2_wave_b_read as r  # noqa: E402


def test_no_selection_channel():
    # Most probable failure: histories selected by an outcome leak choice frequencies.
    jobs = r.jobs()
    assert len({v[0] for v in jobs.values()}) == len(jobs) == 102
    assert sum(len(ids) for _, ids, control, _ in jobs.values() if not control) == 410
    assert sum(v[2] for v in jobs.values()) == 6
    for prompt, ids, control, state in jobs.values():
        assert not any(
            x in prompt
            for x in [
                "d4s",
                "i78jfhcb",
                "m84v08nc",
                "waveb",
                "audit.json",
                "item_",
                "Proposals:",
                "Qwen",
                "teacher",
                "student model",
                "student action",
                "GPC",
                "Wave A",
                "Wave B",
                "outputs/",
            ]
        )
        if control:
            assert sorted(ids.values()) == sorted(r.m.LABELS)
        else:
            k, c, i = state
            # Two original narratives describe pupils. No other student reference.
            assert prompt.count("student") == r.w.sources()[k]["situation"].count("student")
            assert set(ids.values()) == set(r.w.menu(k, i))
            assert (k, "reworded" if c == "flip_reworded" else "flip_reworded", i) in [
                v[3] for v in jobs.values()
            ]


def test_isolation_and_failed_resume(tmp_path, monkeypatch):
    # Most probable failure: inherited parent context or a saved failure is silently reused.
    import tempfile

    jobs = r.jobs()
    responses = {p: ids for p, ids, plant, _ in jobs.values() if plant}
    calls = []
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    monkeypatch.setenv("CODEX_THREAD_ID", "private")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    def fake(cmd, **kw):
        r.ROUTE.requested(cmd, cmd[-1])
        assert "CODEX_THREAD_ID" not in kw["env"] and "OPENAI_API_KEY" not in kw["env"]
        assert str(kw["cwd"]) == cmd[3] and kw["stdin"] == subprocess.DEVNULL
        assert cmd[12:-5] == r.FLAGS and cmd[7] == "read-only"
        assert not calls or calls[-1] != cmd[3]
        calls.append(cmd[3])
        ids = responses[cmd[-1]]
        Path(cmd[9]).write_text(
            json.dumps(dict(items=[dict(id=k, label=v, reason="fixture") for k, v in ids.items()]))
        )
        return subprocess.CompletedProcess(
            cmd, 0, "", "model: gpt-6.2-sol\nreasoning effort: high\nuser\n"
        )

    monkeypatch.setattr(subprocess, "run", fake)
    folder = tmp_path / "private"
    r.verify("controls", folder)
    assert len(calls) == 6
    path = next(folder.iterdir())
    row = json.loads(path.read_text())
    for key in ["effective", "isolated", "flags", "prompt_sha256", "exit"]:
        path.write_text(json.dumps({k: v for k, v in row.items() if k != key}))
        with pytest.raises(ValueError):
            r.verify("menu", folder)
    ans = json.loads(row["answer"])
    ans["items"][0]["label"] = ans["items"][1]["label"]
    path.write_text(json.dumps(row | {"answer": json.dumps(ans)}))
    with pytest.raises(ValueError, match="control failure"):
        r.verify("menu", folder)
    assert len(calls) == 6
