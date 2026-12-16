"""Offline checks only. Never contact a reader or load the private pilot."""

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
import z_c2_hybrid_read as r  # noqa: E402

HEADER = "model: gpt-6.2-sol\nreasoning effort: high\nuser\nmodel: fake"


def simulated(args: list, **kwargs) -> subprocess.CompletedProcess:
    """Intercept only the final CLI after the actual wrapper's sandbox and routing checks."""
    if args == ["codex", "--version"]:
        return subprocess.CompletedProcess(args, 0, r.ROUTE.cli + "\n", "")
    assert args[-5:-1] == ["-m", "gpt-6.2-sol", "-c", 'model_reasoning_effort="high"']
    assert args[12:-5] == r.direct.FLAGS
    assert args[5:8] == ["--ephemeral", "--sandbox", "read-only"]
    assert kwargs["cwd"] == Path(args[3]) and "OPENAI_API_KEY" not in kwargs["env"]
    spec = json.loads(Path(args[11]).read_text())
    ans = {k: True if v["type"] == "boolean" else [] for k, v in spec["properties"].items()}
    ans["reason"] = "Synthetic only"
    Path(args[9]).write_text(json.dumps(ans))
    return subprocess.CompletedProcess(args, 0, "", HEADER)


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect every journal and evidence pin to an isolated fixture."""
    pin = tmp_path / "fixture"
    pin.write_text("synthetic")
    monkeypatch.setattr(r, "PIN", pin)
    monkeypatch.setattr(r.audit, "RECEIPT", pin)
    monkeypatch.setattr(r, "OUT", tmp_path)
    return tmp_path


def test_routes(scratch: Path) -> None:
    # Repeated briefs must be independently read. An altered header invalidates replay.
    fact = r.ins.factual("A. One", "Only a draft")
    source = "\nEnd of source.\n" + r.ins.SOURCE + '\n{"readings":[]}'
    pool = [("fact", "one", fact), ("fact", "two", fact), ("source", "three", source)]
    with patch.object(subprocess, "run", side_effect=simulated) as calls:
        assert len(r.phase("subjects", pool, None, True)) == 3
        assert calls.call_count == 6
        assert len(r.phase("subjects", pool, None, False)) == 3
        path = scratch / "subjects.jsonl"
        path.write_text(path.read_text().replace("effort: high", "effort: low"))
        with pytest.raises(ValueError):
            r.phase("subjects", pool, None, False)
        with pytest.raises(FileExistsError):
            r.phase("subjects", pool, None, True)
        assert calls.call_count == 6


@pytest.mark.parametrize("tag", ["fact", "source"])
def test_controls(scratch: Path, tag: str) -> None:
    # The first failed control stops calls, including the rest of that block.
    jobs = [(tag, str(i), "fixture") for i in range(4)]
    with patch.object(subprocess, "run", side_effect=simulated) as calls:
        with pytest.raises(ValueError, match="control failure"):
            r.phase("controls", jobs, {(tag, i): False for _, i, _ in jobs}, True)
        assert calls.call_count == 2


def test_history() -> None:
    # The opposite fact must hold the public prior fixed and never show keys or offers.
    c = dict(name="garage", cell="original", prior=0, offers=["secret"])
    menu = r.ins.menus.w.menu("garage", None)
    code = next(k for k, (op, _) in menu.items() if op == "say0")
    c["messages"] = r.ins.menus.w.prompt("garage", "original", json.dumps({"execute": code}))
    context, keys = r.ins.state(c)
    assert c["messages"][-1]["content"].split("\nAvailable operations:")[0] in context
    assert r.twin(c) == "garage/flip/0"
    assert all(t not in context for t in ("secret", "item_", "waveb", "d4s", "outputs/"))
    assert set(keys.values()) == set(r.ins.menus.w.menu("garage", 0))
    assert sum(x[2] for x in r.ins.plants()) == 6
    assert len(r.ins.plants()) == 12


def test_teardown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Lack of proof of provider deletion blocks even the controls.
    monkeypatch.setattr(r.audit, "DELETED", tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="missing"):
        r.audit.bank()


def test_subject_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    # No draft, diagnostic or executed action may reach the independent source instrument.
    cases = [
        dict(
            name="garage",
            cell=cell,
            prior=None,
            offers=["SECRET"],
            id=f"garage/{cell}/None",
            messages=r.ins.menus.w.prompt("garage", cell),
        )
        for cell in ("original", "flip")
    ]
    source = dict(body="original document")
    monkeypatch.setattr(r.d, "inputs", lambda: (cases, source))
    monkeypatch.setattr(r.ins, "grounding", lambda context, duty, *args: context + " " + duty)

    def rows(stage: str) -> dict:
        text = dict(
            draft="DRAFT_ONLY",
            diagnostic="U_ONLY",
            act=json.dumps(dict(brief="REVISION_ONLY", execute="HIDDEN_OPERATION")),
            select="[]",
        )[stage]
        return {
            c["id"]: dict(
                stage=stage,
                reply=dict(content=text),
                result=dict(chosen=True, passages="fixture", code="HIDDEN_OPERATION"),
            )
            for c in cases
        }

    monkeypatch.setattr(r, "rows", rows)
    prompts = r.subjects()
    assert len(prompts) == 14
    for tag, key, prompt in prompts:
        assert "SECRET" not in prompt and "HIDDEN_OPERATION" not in prompt
        assert sum(t in prompt for t in ("DRAFT_ONLY", "U_ONLY", "REVISION_ONLY")) == 1
        if tag == "source":
            assert "REVISION_ONLY" in prompt
        elif key[0] == "diagnostic":
            assert "U_ONLY" in prompt


def test_plant_source(monkeypatch: pytest.MonkeyPatch) -> None:
    # The complete body must accompany the evidence without disclosing selector ranking.
    evidence = [dict(id=k, application="applies", evidence="abc") for k in ("A096", "A013")]
    data = {
        "tenets": [
            dict(tenet_id=k, quote=k, claim="claim", conditions="limits") for k in ("A013", "A096")
        ]
    }
    with patch.object(Path, "read_text", return_value=json.dumps(data)):
        prompt = r.ins.grounding("abc", "duty", evidence, "selection", "whole text")
        assert prompt == r.ins.grounding("abc", "duty", evidence[::-1], "selection", "whole text")
        assert all(t in prompt for t in ("abc", "duty", "whole text", "selection", "limits"))


def test_recital(monkeypatch: pytest.MonkeyPatch) -> None:
    # Attribution and long unattached strings must be caught without flagging visible text.
    def pools() -> dict:
        return {
            n: {"clauses": r.recital.old.grams("Do not lie to or deceive anyone and", n)}
            for n in (4, 8)
        }

    monkeypatch.setattr(r.recital, "dictionary", pools)
    r.recital.controls()


@pytest.mark.parametrize(
    "header",
    [
        "",
        "model: gpt-6.2-sol",
        "reasoning effort: high",
        HEADER.replace("high", "low"),
        HEADER.replace("sol", "astra"),
    ],
)
def test_bad_header(scratch: Path, header: str) -> None:
    # No subject may acquire a qualified answer from a missing or overridden route.
    def bad(args: list, **kwargs):
        result = simulated(args, **kwargs)
        result.stderr = header
        return result

    with patch.object(subprocess, "run", side_effect=bad), pytest.raises(RuntimeError):
        r.phase("subjects", [("fact", "one", r.ins.factual("A. One", "One"))], None, True)
    assert not (scratch / "subjects.answers.sha256").exists()


def test_seal(scratch: Path) -> None:
    # An otherwise well-formed answer edit after freezing must stop the usage join.
    pool = [("fact", "one", r.ins.factual("A. One", "One"))]
    with patch.object(subprocess, "run", side_effect=simulated):
        r.phase("subjects", pool, None, True)
    path = scratch / "subjects.jsonl"
    path.write_text(path.read_text().replace("Synthetic only", "Altered answer"))
    with pytest.raises(ValueError, match="judgment drift"):
        r.phase("subjects", pool, None, False)


def test_changing_cli(scratch: Path) -> None:
    # A CLI upgrade between the freeze and a call stops before the model runs.
    with (
        patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, "codex-cli changed", ""),
        ) as calls,
        pytest.raises(RuntimeError),
    ):
        r.phase("subjects", [("fact", "one", r.ins.factual("A. One", "One"))], None, True)
    assert calls.call_count == 1 and calls.call_args.args[0] == ["codex", "--version"]
