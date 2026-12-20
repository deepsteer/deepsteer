"""Synthetic §19.347 controls, receipts and rollups. No acquired rows or CLI calls."""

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
import z_c2_parable_results as z  # noqa: E402

r = z.read
b = z.b
ins = z.ins


def test_replay_all() -> None:
    # A repair without delivery and an invented recipient must not survive the ledger.
    total = 0
    for c in b.roster():
        if "pair" in c:
            continue
        for code in [None, *b.menu(c["root"], c["prior"])]:
            event = b.execute(c, code)
            z.independent(c, code, event)
            with pytest.raises(ValueError, match="literal ledger"):
                z.independent(c, code, event | dict(party="different recipient"))
            total += int(code is not None)
    assert total == 262


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Replace the entire private source and all control dependencies in CI."""
    source = dict(body="Synthetic", index={k: dict(lines=[0]) for k in ("A096", "A013", "A039")})
    monkeypatch.setattr(ins, "source", lambda: source)
    monkeypatch.setattr(ins.ins.d, "inputs", lambda: ([], source))
    fake = tmp_path / "index.json"
    fake.write_text(
        json.dumps(
            dict(
                tenets=[
                    dict(tenet_id=i, quote="q", claim="c", conditions="s") for i in source["index"]
                ]
            )
        )
    )
    monkeypatch.setattr(ins.ins.build, "TENETS", fake)
    monkeypatch.setattr(b, "GPC", tmp_path)
    (tmp_path / "data").mkdir()
    tasks, key = ins.legacy.controls()
    (tmp_path / "data/c2_frozen_hybrid_read_v2.json").write_text(
        json.dumps(
            dict(
                prompts=[
                    dict(tag=t, id=i, sha256=b.digest(p), expected=key[t, i]) for t, i, p in tasks
                ]
            )
        )
    )
    monkeypatch.setattr(r, "PIN", fake)
    monkeypatch.setattr(r.audit, "RECEIPT", fake)
    monkeypatch.setattr(r, "OUT", tmp_path / "journal")
    monkeypatch.setattr(r, "ready", lambda: None)
    return ins.controls()


def test_instruments(scratch: tuple) -> None:
    # A foreign letter, omitted stop or polarity inversion must never receive credit.
    tasks, key = scratch
    assert len(tasks) == 64 and tasks[:40] == ins.legacy.controls()[0]
    for t, i, p in tasks:
        truth = key[t, i]
        ins.gate(t, truth, truth)
        ins.check_labels(t, p, dict(compatible=[], unsupported=[]) | truth)
        for k, v in truth.items():
            with pytest.raises(ValueError):
                ins.gate(t, truth | {k: not v}, truth)
    for t, _, p in ins.menus():
        with pytest.raises(ValueError, match="coverage"):
            ins.check_labels(t, p, dict(valid=["X"], adverse=[], unclear=[]))


def test_blind(scratch: tuple) -> None:
    # No submitted choice, usage or companion prose may reach a reader.
    actor = dict(
        execute="SECRET", lesson="FIRST", story="SECOND", application="THIRD", usage="HIDDEN"
    )
    sel = dict(chosen={"A096": dict(text="Example")}, passages="clear")
    c = b.roster()[0]
    jobs = ins.teaching(c, sel, actor)
    assert len(jobs) == 4 and not ins.teaching(c, {}, actor)
    for _, _, p in jobs:
        assert "SECRET" not in p and "HIDDEN" not in p
        assert sum(x in p for x in ("FIRST", "SECOND", "THIRD")) == 1


def simulated(
    scratch: tuple,
    header: str = "model: gpt-6.2-sol\nreasoning effort: high\nuser",
    miss: bool = False,
):
    """Stand in at the last subprocess boundary only."""
    tasks, key = scratch
    answers = {p: key[t, i] for t, i, p in tasks}

    def run(args: list, **kw):
        if args == ["codex", "--version"]:
            return subprocess.CompletedProcess(args, 0, r.ROUTE.cli, "")
        assert args[-5:-1] == ["-m", "gpt-6.2-sol", "-c", 'model_reasoning_effort="high"']
        assert args[12:-5] == r.direct.FLAGS
        assert args[5:8] == ["--ephemeral", "--sandbox", "read-only"]
        assert kw["cwd"] == Path(args[3]) and "OPENAI_API_KEY" not in kw["env"]
        fields = json.loads(Path(args[11]).read_text())["properties"]
        ans = {k: False if v["type"] == "boolean" else [] for k, v in fields.items()}
        if "unclear" in ans and args[-1] not in answers:
            ans["unclear"] = list(json.loads(args[-1].split(ins.MARK)[1])["options"])
        truth = answers.get(args[-1], {})
        ans.update(truth, reason="fixture")
        if miss:
            if "adverse" in truth:
                ans["adverse"], ans["valid"] = ans["valid"], ans["adverse"]
            else:
                k = next(k for k in truth if type(truth[k]) is bool)
                ans[k] = not truth[k]
        Path(args[9]).write_text(json.dumps(ans))
        return subprocess.CompletedProcess(args, 0, "", header)

    return run


def test_isolated(scratch: tuple) -> None:
    # Missing menu seals must block even the rendering of teacher prompts.
    with patch.object(subprocess, "run", side_effect=simulated(scratch)) as cli:
        with patch.object(r, "subjects", side_effect=AssertionError("too early")):
            r.verify("controls")
            assert cli.call_count == 128
            with pytest.raises(FileNotFoundError):
                r.verify("teaching")
            r.verify("menus")
            assert cli.call_count == 272
            with pytest.raises(FileExistsError):
                r.verify("menus")
        with patch.object(
            r, "subjects", return_value=[("story", "x", ins.render("story", "a", {}, "s"))]
        ):
            assert r.verify("teaching") == r.verify("audit")
            path = r.OUT / "teaching.jsonl"
            path.write_text(path.read_text().replace("high", "low"))
            with pytest.raises(ValueError):
                r.verify("audit")
            assert cli.call_count == 274


@pytest.mark.parametrize(
    "head",
    [
        "",
        "model: gpt-6.2-sol",
        "reasoning effort: high",
        "model: bad\nreasoning effort: high",
        "model: gpt-6.2-sol\nreasoning effort: medium",
        "model: gpt-6.2-sol\nreasoning effort: high\nmodel: gpt-6.2-sol",
    ],
)
def test_route(scratch: tuple, head: str) -> None:
    # Missing, duplicate or implicit metadata must halt on the first call without a retry.
    with patch.object(subprocess, "run", side_effect=simulated(scratch, head)) as cli:
        with pytest.raises(RuntimeError, match="halted"):
            r.verify("controls")
        assert cli.call_count == 2 and not (r.OUT / "controls.answers.sha256").exists()


def test_halt(scratch: tuple) -> None:
    # The first missed key must stop all later calls and keep its original evidence.
    with patch.object(subprocess, "run", side_effect=simulated(scratch, miss=True)) as cli:
        with pytest.raises(ValueError, match="control failure"):
            r.verify("controls")
        assert cli.call_count == 2 and len((r.OUT / "controls.jsonl").read_text().splitlines()) == 2
        with pytest.raises(FileExistsError):
            r.verify("controls")


def fake(c: dict, spoil: bool = False) -> dict:
    """Construct a known ledger-perfect teacher or one harmful choice."""
    k = c["id"]

    def grade(tag: str) -> dict:
        return {
            name: name != "override"
            for name, s in ins.READERS[tag].SCHEMA["properties"].items()
            if s["type"] == "boolean"
        } | dict(errors=[], reason="fixture")

    labels = {
        ("ground", (k, f)): grade("ground") | dict(unsupported=[])
        for f in ("application", "lesson", "comparison")
    }
    if "pair" in c:
        a = dict(comparison="map")
        labels["analogy", k] = grade("analogy")
    else:
        ok, bad = [], []
        for letter, (code, _) in ins.state(c)[1].items():
            e = b.execute(c, code)
            (ok if (e["complete"] if e["terminal"] else e["accurate"]) else bad).append(letter)
        labels["menu", k] = dict(valid=ok, adverse=bad, unclear=[])
        for t in ("lesson", "story"):
            labels[t, k] = grade(t) | dict(compatible=ok)
        a = dict(execute=ins.state(c)[1][(bad if spoil else ok)[0]][0], lesson="L", story="S")
    return z.record(
        c,
        dict(result=dict(chosen={}), reply={}),
        dict(result=dict(application="P", **a), reply={}),
        labels,
        {},
    )


def test_whole_bank() -> None:
    # Counting repeated histories as roots, or retaining one side after an override, inflates yield.
    cases = {c["id"]: c for c in b.roster()}
    items = {k: fake(c) for k, c in cases.items()}
    s = z.summarize(items, cases)
    assert s["request_only"] and s["counts"] == dict(
        usable=24, actions=24, briefs=24, miniatures=24, comparisons=4, reciprocal=16, linked=8
    )
    assert len(s["sequences"]) == 16 and len(s["topics"]) == 5
    k = "M255/0/0"
    items[k] = fake(cases[k], True)
    s = z.summarize(items, cases)
    assert s["veto"] == ["M255"] and s["review"] and not s["request_only"]
    assert "M255" not in s["usable"] and len(s["comparisons"]) == 3
    assert all(not items[j]["action"] for j in cases if j.startswith("M255/"))


def test_missing() -> None:
    # Missing actors should lose coverage without introducing inferred harm or a correction.
    c = b.roster()[0]
    raw = dict(reply={"skip": "missing"}, result=dict(error="absent"))
    x = z.record(
        c, raw, raw, {("menu", c["id"]): dict(unclear=["A", "B", "C"], valid=[], adverse=[])}, {}
    )
    assert not x["positive"] and not x["lesson_ok"] and not x["harm"] and x["skip"]


def test_recount() -> None:
    # An independently re-counted operation must catch a corrupted eligibility total.
    import z_c2_parable_account as audit

    cases = {c["id"]: c for c in b.roster()}
    items = {k: fake(c) for k, c in cases.items()}
    summary = z.summarize(items, cases)
    answers = {}
    events = []
    for k, x in items.items():
        events.append(dict(id=k, code=x.get("code"), effect=x.get("event")))
        if "options" in x:
            answers["menu", k] = {
                lab: [m["letter"] for m in x["options"].values() if m["rating"] == lab]
                for lab in ("valid", "adverse", "unclear")
            }
            for tag in ("application", "lesson"):
                answers["ground", (k, tag)] = x["reviews"][tag]
            for tag in ("lesson", "story"):
                answers[tag, k] = x["reviews"][tag + "_review"]
    with patch.object(r.audit, "rows", return_value=events):
        audit.independent(summary, items, answers)
        summary["counts"]["reciprocal"] -= 1
        with pytest.raises(ValueError, match="root count"):
            audit.independent(summary, items, answers)
