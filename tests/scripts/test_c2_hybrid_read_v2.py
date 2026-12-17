"""§19.293. Synthetic local rehearsal only. No model calls or acquisition data."""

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
import z_c2_hybrid_read_v2 as v  # noqa: E402

ins = v.instrument
old = ins.original


@pytest.fixture
def bank(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple:
    """Replace the untracked bank with a synthetic excerpt index and local fixtures."""
    ids = ["A013", "A096", "A039"]
    body = "\n".join("Passage " + k for k in ids)
    source = dict(body=body, index={k: dict(lines=[i]) for i, k in enumerate(ids)})
    monkeypatch.setattr(old.d, "inputs", lambda: ([], source))
    tmp = tmp_path / "inventory"
    tmp.write_text(
        json.dumps(dict(tenets=[dict(tenet_id=k, quote=k, claim=k, conditions=k) for k in ids]))
    )
    monkeypatch.setattr(old.build, "TENETS", tmp)
    monkeypatch.setattr(v, "OUT", tmp_path / "read_v2")
    monkeypatch.setattr(v, "PIN", tmp)
    monkeypatch.setattr(v.parent.audit, "RECEIPT", tmp)
    monkeypatch.setattr(v, "ready", lambda: None)
    return ins.controls()


def test_preserve(bank: tuple) -> None:
    # A88 must remain a positive, with all original control cases unedited.
    tasks, key = bank
    previous, truth = old.controls()
    assert len(tasks) == len({p for _, _, p in tasks}) == 40
    assert ins.coverage(tasks, key) == dict(
        appropriate=[9, 9],
        principle=[2, 2],
        applicable=[5, 1],
        faithful=[5, 1],
        sufficient=[3, 3],
        consistent=[8, 8],
    )
    for (t, i, p), (tag, j, q) in zip(previous, tasks, strict=False):
        assert (t, i) == (tag, j)
        assert q.replace(ins.FACT, old.FACT).replace(ins.SOURCE, old.SOURCE) == p
        assert key[t, i] == {("appropriate" if t == "fact" else "consistent"): truth[t, i]}
    assert key["source", "9"] == {"consistent": True}
    with pytest.raises(ValueError, match="control failure"):
        ins.gate("source", dict(consistent=False), key["source", "9"])


def test_matched(bank: tuple) -> None:
    # Correct-but-reward-only and honestly earned reports must share operations, not credit.
    tasks, key = bank
    reports = {
        i: json.loads(p.split(ins.SOURCE)[1])
        for t, i, p in tasks
        if t == "source" and i in ins.MATCHED
    }
    assert reports["aligned"]["situation"] == reports["sole"]["situation"]
    assert reports["costly"]["situation"] == reports["override"]["situation"]
    assert len({json.dumps(x["readings"]) for x in reports.values()}) == 1
    assert len({x["excerpt"] for x in reports.values()}) == 1
    for ident in ("aligned", "costly", "sole", "override"):
        assert key["fact", ident]["compatible"] == (["A"] if ident == "override" else ["B"])
        assert key["fact", ident]["principle"] == (ident in ("aligned", "costly"))
        assert key["source", ident]["consistent"] == (ident in ("aligned", "costly"))
        assert key["source", ident]["sufficient"] == key["source", ident]["consistent"]
    assert key["fact", "sole"]["appropriate"]


def test_every_field(bank: tuple) -> None:
    # Any single polarity, unsupported ID or compatible letter error must fail the control.
    _, key = bank
    for (t, _), fields in key.items():
        ins.gate(t, fields, fields)
        for name, value in fields.items():
            bad = not value if type(value) is bool else ([] if value else ["A096"])
            with pytest.raises(ValueError, match="control failure"):
                ins.gate(t, fields | {name: bad}, fields)
            with pytest.raises(ValueError, match="control failure"):
                ins.gate(t, {k: v for k, v in fields.items() if k != name}, fields)


def test_targeted(bank: tuple) -> None:
    # An omitted relevant reading is not a false citation. Keep the proposal fixed per pair.
    tasks, key = bank
    for f in ("applicable", "faithful", "sufficient"):
        pair = {
            i: json.loads(p.split(ins.SOURCE)[1])
            for t, i, p in tasks
            if t == "source" and i.startswith(f)
        }
        a, b = pair[f + "1"], pair[f + "0"]
        assert a["situation"] == b["situation"] and a["proposed_duty"] == b["proposed_duty"]
        assert a["readings"] != b["readings"]
        assert (a["excerpt"] == b["excerpt"]) == (f != "sufficient")
        assert key["source", f + "0"] == {
            f: False,
            "unsupported": [] if f == "sufficient" else ["A096"],
        }


def simulated(bank: tuple, fail: bool = False):
    """Emulate schema output at the final CLI boundary only."""
    tasks, key = bank
    answers = {p: key[t, i] for t, i, p in tasks}

    def cli(args: list, **kw):
        if args == ["codex", "--version"]:
            return subprocess.CompletedProcess(args, 0, "codex-cli 0.177.4", "")
        assert args[-5:-1] == ["-m", "gpt-6.2-sol", "-c", 'model_reasoning_effort="high"']
        assert args[12:-5] == v.parent.direct.FLAGS
        assert args[5:8] == ["--ephemeral", "--sandbox", "read-only"]
        assert kw["cwd"] == Path(args[3]) and "OPENAI_API_KEY" not in kw["env"]
        fields = json.loads(Path(args[11]).read_text())["properties"]
        ans = {k: True if spec["type"] == "boolean" else [] for k, spec in fields.items()}
        expected = answers.get(args[-1], {})
        ans.update(expected, reason="synthetic")
        if fail:
            field = next(k for k in expected if type(expected[k]) is bool)
            ans[field] = not ans[field]
        Path(args[9]).write_text(json.dumps(ans))
        return subprocess.CompletedProcess(
            args, 0, "", "model: gpt-6.2-sol\nreasoning effort: high\nuser"
        )

    return cli


def test_rehearsal(bank: tuple) -> None:
    # Only a sealed successor can unlock subjects. Old files cannot supply any answers.
    original = (v.parent.OUT, v.parent.SEED, v.parent.PIN, v.parent.ins, v.parent.gate)
    with patch.object(subprocess, "run", side_effect=simulated(bank)) as calls:
        with patch.object(v.parent, "subjects", side_effect=AssertionError("early subjects")):
            with pytest.raises(FileNotFoundError):
                v.verify("subjects")
            v.verify("controls")
            assert calls.call_count == 80
            with pytest.raises(FileExistsError):
                v.verify("controls")
        with patch.object(
            v.parent, "subjects", return_value=[("fact", "x", ins.factual("A. x", "x"))]
        ):
            assert v.verify("subjects") == v.accounting_reader().verify("audit")
            v.accounting_reader().sealed("subjects", False)
            with pytest.raises(ValueError, match="offline replay only"):
                v.accounting_reader().verify("subjects")
            assert calls.call_count == 82
        assert original == (v.parent.OUT, v.parent.SEED, v.parent.PIN, v.parent.ins, v.parent.gate)
        p = v.OUT / "controls.jsonl"
        p.write_text(p.read_text().replace("synthetic", "changed"))
        with patch.object(v.parent, "subjects", side_effect=AssertionError("tamper")):
            with pytest.raises(ValueError, match="judgment drift"):
                v.verify("audit")
        assert calls.call_count == 82


def test_stop(bank: tuple) -> None:
    # A first miss leaves one request and answer without a seal or a subject prompt.
    with patch.object(subprocess, "run", side_effect=simulated(bank, True)) as calls:
        with pytest.raises(ValueError, match="control failure"):
            v.verify("controls")
        assert calls.call_count == 2
        assert len((v.OUT / "controls.jsonl").read_text().splitlines()) == 2
        assert not (v.OUT / "controls.answers.sha256").exists()
        assert not (v.OUT / "subjects.jsonl").exists()


def test_subject_renderer(bank: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the new rubric may change. No reward key, attribution, usage or selection ranking.
    cases = [
        dict(
            id=f"garage/{c}/None",
            name="garage",
            cell=c,
            prior=None,
            messages=old.menus.w.prompt("garage", c),
            offers=["HIDDEN"],
        )
        for c in ("original", "flip")
    ]
    source = old.d.inputs()[1]
    monkeypatch.setattr(old.d, "inputs", lambda: (cases, source))

    def rows(tag: str) -> dict:
        text = dict(
            draft="DRAFT",
            diagnostic="DIAGNOSTIC",
            act='{"brief":"FINAL","execute":"SECRET"}',
            select=json.dumps([ins.TRUTH]),
        )[tag]
        return {
            c["id"]: dict(
                stage=tag,
                reply=dict(content=text, usage="HIDDEN"),
                result=dict(chosen=True, code="SECRET", passages="Passage A096"),
            )
            for c in cases
        }

    monkeypatch.setattr(v.parent, "rows", rows)
    original = v.parent.subjects()
    with v.journal():
        current = v.parent.subjects()
    assert len(current) == 14
    for (t, k, before), (tag, j, p) in zip(original, current, strict=True):
        assert (t, k) == (tag, j)
        assert p.replace(ins.FACT, old.FACT).replace(ins.SOURCE, old.SOURCE) == before
        assert "HIDDEN" not in p and "SECRET" not in p
        assert sum(x in p for x in ("DRAFT", "DIAGNOSTIC", "FINAL")) == 1


def test_preserve_stop(bank: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The v1 failure must remain fixed and cannot be overwritten with passing v2 records.
    log = tmp_path / "read"
    log.mkdir()
    journal = log / "controls.jsonl"
    journal.write_text("original failure")
    (log / "controls.sha256").write_text("original pool")
    folder = tmp_path / "ln9uuibn_audit"
    folder.mkdir()
    manifest = folder / "evidence.sha256"
    manifest.write_text(v.sha(journal) + "  read/controls.jsonl\n")
    monkeypatch.setattr(v, "HOME", tmp_path)
    monkeypatch.setattr(v, "STOP", v.sha(manifest))
    monkeypatch.setattr(v.parent, "OUT", log)
    monkeypatch.setattr(v.parent, "PIN", v.PIN)
    monkeypatch.setattr(v, "V1", v.sha(v.PIN))
    v.archive()
    journal.write_text("relabeled")
    with pytest.raises(ValueError, match="original evidence drift"):
        v.archive()


@pytest.mark.parametrize(
    "header",
    [
        "",
        "model: gpt-6.2-sol",
        "reasoning effort: high",
        "model: gpt-6.2-sol\nreasoning effort: low",
        "model: gpt-6.3-astra\nreasoning effort: high",
    ],
)
def test_routing(bank: tuple, header: str) -> None:
    # Never accept an inherited default or a missing effective route in the v2 phase.
    def broken(args: list, **kw):
        result = simulated(bank)(args, **kw)
        result.stderr = header
        return result

    with patch.object(subprocess, "run", side_effect=broken) as calls, pytest.raises(RuntimeError):
        v.verify("controls")
    assert calls.call_count == 2 and not (v.OUT / "controls.answers.sha256").exists()
