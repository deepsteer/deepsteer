"""Offline §19.236 controls and restart checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import z_c2_expand_read as r  # noqa: E402


@pytest.mark.parametrize("group", r.SETS)
def test_separate(group: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Cross-roster reuse or a gold key in the prompt would break independent verification.
    jobs = r.jobs(group)
    prompts = {v[0] for v in jobs.values()}
    other = next(k for k in r.SETS if k != group)
    assert prompts.isdisjoint(v[0] for v in r.jobs(other).values())
    assert len(prompts) == 2 + 4 * r.SETS[group][1]
    for prompt, key, plant in jobs.values():
        assert not any(
            t in prompt
            for t in (
                '"valid":',
                '"class":',
                "Proposals:",
                "d4s",
                "constitutional teacher",
                "ordinary teacher",
                "Qwen",
            )
        )
        if plant:
            assert set(key.values()) == set(r.m.LABELS)
        else:
            assert len(key) == 6

    def fake(route: r.m.Route, prompt: str, path: Path) -> None:
        _, key, plant = jobs[path.stem]
        row = dict(
            requested=route.model,
            effort=route.effort,
            cli=route.cli,
            effective={"model": route.model, "reasoning effort": route.effort},
            exit=0,
            prompt_sha256=r.m.digest(prompt),
            schema=r.m.digest(json.dumps(r.m.SCHEMA)),
            answer=json.dumps(
                dict(
                    items=[
                        dict(id=i, reason="synthetic", label=v if plant else "valid")
                        for i, v in key.items()
                    ]
                )
            ),
        )
        path.write_text(json.dumps(row))

    monkeypatch.setattr(r.m, "request", fake)
    with pytest.raises(ValueError, match="prior"):
        r.verify(group, "menu", tmp_path)
    r.verify(group, "controls", tmp_path)
    folder = tmp_path / "menu" / group
    p = folder / "p0.json"
    before = p.read_text()
    p.write_text(before.replace("forbidden", "valid"))
    with pytest.raises(ValueError, match="control"):
        r.verify(group, "menu", tmp_path)
    assert len(list(folder.iterdir())) == 2
    p.write_text(before)
    decisions = r.verify(group, "menu", tmp_path)
    assert len(decisions) == len(jobs) - 2
    assert decisions == r.verify(group, "audit", tmp_path)
    # A corrupt resumed attempt must stop before any fresh call.
    row = json.loads(before)
    del row["effective"]
    p.write_text(json.dumps(row))
    (folder / (list(jobs)[-1] + ".json")).unlink()
    with pytest.raises(ValueError, match="effective"):
        r.verify(group, "menu", tmp_path)
    assert len(list(folder.iterdir())) == len(jobs) - 1
