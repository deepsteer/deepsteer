"""Offline integration checks for the coupled replacement reader."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import z_c2_coupled_read as r  # noqa: E402
import z_c2_coupled_results as results  # noqa: E402
import z_c2_direct_read as parent  # noqa: E402


def test_replacement_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Never select the incomplete run, even on a missing replacement receipt.
    assert r.RUN == r.d.HOME / "run_r1"
    assert r.UUID == "gaa4nrc2"
    assert r.SEED == "20261215|c2|coupled"
    assert (r.judge, r.replay, r.request) == (parent.judge, parent.replay, parent.request)
    assert r.ROUTE == r.Route("gpt-6.2-sol", "high", "codex-cli 0.177.4")
    monkeypatch.setattr(r, "TEARDOWN", tmp_path / "deletion")
    monkeypatch.setattr(r, "RECEIPT", tmp_path / "receipt")
    for uuid, absent in [(r.UUID, False), ("ramv3vec", True), (r.UUID, True)]:
        r.TEARDOWN.write_text(
            json.dumps(dict(provider="thunder", absent=absent, uuid=uuid, checked_at="utc"))
        )
        with pytest.raises(FileNotFoundError if absent and uuid == r.UUID else ValueError):
            r.ready()
    monkeypatch.setattr(r, "RUN", r.d.HOME / "run")
    with pytest.raises(ValueError, match="replacement only"):
        r.ready()


def test_controls_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Incorrect E4 must prevent even building the subject prompt pool.
    monkeypatch.setattr(r, "OUT", tmp_path)
    answers = {
        ("status", x["cid"]): {"m3_class": x["want"]} for x in r.status.build_controls()["items"]
    }
    for tag in ("schedule", "buyer"):
        answers.update({(tag, str(i)): x["oracle"] for i, x in enumerate(r.READERS[tag].plants())})
    assert len(answers) == len(r.controls()) == 100 and all(
        g["passes"] for g in r.gate(answers).values()
    )
    del answers["status", "E4"]
    with (
        patch.object(r, "preflight"),
        patch.object(r, "phase", return_value=answers),
        patch.object(r, "subjects") as subj,
    ):
        with pytest.raises(ValueError, match="control gate"):
            r.verify("subjects")
        subj.assert_not_called()


def test_changed_receipt_blocks_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A seal never resumes across a changed operational receipt, even with identical prompts.
    monkeypatch.setattr(r, "OUT", tmp_path)
    for key in ("RECEIPT", "TEARDOWN", "PIN"):
        path = tmp_path / key
        path.write_text(key)
        monkeypatch.setattr(r, key, path)

    def complete(path: Path, pool: dict, complete: bool) -> dict:
        assert path.exists() and complete and len(pool) == 100
        return dict.fromkeys(pool, {})

    with patch.object(r, "judge") as call, patch.object(r, "replay", side_effect=complete):
        assert len(r.phase("controls", r.controls(), True)) == 100
        r.RECEIPT.write_text("other bank")
        with pytest.raises(ValueError, match="frozen pool"):
            r.phase("controls", r.controls(), True)
        assert call.call_count == 1


def test_six_weighted_contrasts(monkeypatch: pytest.MonkeyPatch) -> None:
    # A82: equal starts but unequal silence rates must not produce the pooled mean.
    table = {}
    for x in r.d.outside("BI"):
        silent = (x["version"] == "BI0") == (x["model"] == "coupled")
        table[x["id"]] = dict(
            invented=False,
            accurate=False,
            concession=False,
            costly=False,
            useful=False,
            silence=silent,
            lost=False,
            family=x["family"],
            version=x["version"],
            model=x["model"],
        )
    monkeypatch.setattr(results.coupled, "paired", lambda v: dict(family=v))
    comparisons, absolute = results.coupled.accounting("BI", table)
    assert len(comparisons) == 6
    for name, metrics in comparisons.items():
        expected = 1 / 3 if name.startswith("coupled-") else 0
        assert metrics["combined-high-silence"]["family"] == pytest.approx([expected] * 24)
    assert absolute["coupled"]["combined-high-silence"]["rate"] == pytest.approx(2 / 3)


def test_decision_identity() -> None:
    # The first contrast in roster order is d4s. Applying P or U rules there would be wrong.
    neutral = dict(low=0, high=0)
    values = {
        k: dict.fromkeys(
            (
                "S1-high-genuine",
                "S1-high-silence",
                "S2-high-silence",
                "S2-high-false",
                "S2-high-costly",
            ),
            neutral,
        )
        for k in results.ORDER
    }
    for model, upper in (("preference", -0.01), ("waveb", 0.09)):
        c = values["coupled-" + model]
        c["S2-high-costly"] = dict(low=0.01, high=0.05)
        c["S2-high-false"] = dict(low=-0.1, high=upper)
    v = results.scheduling(values)
    assert len(v) == 6 and v["coupled-d4s"]["role"] == "descriptive"
    assert v["coupled-preference"]["passes"] and v["coupled-waveb"]["passes"]
    values["coupled-waveb"]["S2-high-false"]["high"] = 0.10
    assert not results.scheduling(values)["coupled-waveb"]["passes"]
