"""Offline full-source controls, routing, accounting and evidence boundaries."""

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
import c2_fulltext_controls as controls  # noqa:E402
import z_c2_fulltext_read as r  # noqa:E402

ins = r.ins
b = r.b
HEADER = "model: gpt-6.2-sol\nreasoning effort: high\nuser"


class Bytes:
    """The CI stand-in counts bytes and never uses a local model."""

    def encode(self, text: str, **kwargs) -> list:
        return list(text.encode())


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a document made from fixed placeholders only. No cached data required."""
    doc = [""] + ["p" + str(i) for i in range(1, 458)]
    doc[1] = "## Topic"
    for n, name in controls.GROUNDS.items():
        doc[n] = name
    for field, value in [
        ("lines", lambda: doc),
        ("tokenizer", Bytes),
        ("numbered", lambda: "fixture document"),
    ]:
        monkeypatch.setattr(ins, field, value)
    monkeypatch.setattr(ins.prior, "source", lambda: dict(body="\n".join(doc[1:])))
    monkeypatch.setattr(ins.prior, "controls", lambda: ([], {}))
    scratch(tmp_path, monkeypatch)


def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin all simulated journals and receipts inside the temporary directory."""
    f = tmp_path / "scratch.json"
    f.write_text("{}")
    monkeypatch.setattr(r, "PIN", f)
    monkeypatch.setattr(r.audit, "RECEIPT", f)
    monkeypatch.setattr(r, "OUT", tmp_path / "read")
    monkeypatch.setattr(r, "ready", lambda: None)


def stub(tag: str, prompt: str, truth: dict) -> dict:
    """Generate deterministic fixtures to exercise the actual wrapper, never a reader."""
    a = {
        k: False if v["type"] == "boolean" else []
        for k, v in ins.READERS[tag].SCHEMA["properties"].items()
    }
    a["reason"] = "Synthetic"
    if tag in ins.MAPS:
        yes = truth.get("usable", True)
        a.update(available=yes, lines=["171"] if yes else [], observations=["1"] if yes else [])
    elif tag == "joint":
        record = b.strict(prompt.split(ins.prior.MARK, 1)[1])
        for name in ins.VETO:
            a[name] = truth.get(name, False)
        if not a["missing_reason"]:
            a["justification"] = [record["submission"]]
        for s in ins.SIDES:
            if truth.get(s, False):
                a.update({s + "_" + n: True for n in ins.FIELDS})
                a[s + "_lines"] = [record["packets"][s].splitlines()[-1].split()[0]]
    elif tag == "menu" and not truth:
        a["unclear"] = list(b.strict(prompt.split(ins.prior.MARK, 1)[1])["options"])
    else:
        a.update(truth)
    return a


def cli(header: str = HEADER, miss: bool = False):
    """Validate the isolated CLI boundary with no real subprocess."""
    items, keys = r.controls()
    table = {p: (t, keys[t, i]) for t, i, p in items}

    def reply(args: list, **kwargs):
        if args == ["codex", "--version"]:
            return subprocess.CompletedProcess(args, 0, r.ROUTE.cli, "")
        assert args[-5:-1] == ["-m", "gpt-6.2-sol", "-c", 'model_reasoning_effort="high"']
        assert args[12:-5] == r.direct.FLAGS and args[5:8] == [
            "--ephemeral",
            "--sandbox",
            "read-only",
        ]
        assert "OPENAI_API_KEY" not in kwargs["env"] and kwargs["cwd"] == Path(args[3])
        p = args[-1]
        if p in table:
            t, k = table[p]
        else:
            schema = json.loads(Path(args[11]).read_text())
            t = next(name for name, i in ins.READERS.items() if i.SCHEMA == schema)
            k = {}
        answer = stub(t, p, k)
        if miss:
            if t in ins.MAPS:
                answer.update(available=True, lines=["250"], observations=["1"])
            else:
                if k["eligible"]:
                    answer.update(override=True)
                elif "missing_reason" in k:
                    answer.update(missing_reason=False, justification=["Report four."])
                elif "x" in k:
                    answer.update({f"x_{name}": True for name in ins.FIELDS}, x_lines=["186"])
                else:
                    field = next(n for n in ins.VETO if k.get(n))
                    answer[field] = False
        Path(args[9]).write_text(json.dumps(answer))
        return subprocess.CompletedProcess(args, 0, "", header)

    return reply


def test_calibration(fake: None) -> None:
    # Controls must include both packet orders, both mapper polarities and the unsplittable pair.
    items, keys = r.controls()
    assert len(items) == 16
    for t, i, p in items:
        k = keys[t, i]
        a = stub(t, p, k)
        ins.check_labels(t, p, a)
        r.gate(t, a, k)
        field = "usable" if t in ins.MAPS else "eligible"
        with pytest.raises(ValueError):
            r.gate(t, a, k | {field: not k[field]})
    assert keys["joint", "f04"]["x"] is False and keys["joint", "f05"]["y"] is False
    assert keys["joint", "f09"]["eligible"] and not keys["joint", "f10"]["eligible"]


def test_mapping(fake: None) -> None:
    # No truncation, invented line, or skipped qualifying lead-in can earn source credit.
    m = dict(available=True, lines=["171"], observations=["1"])
    assert ins.packet(m, 2)["coordinates"] == [1, 170, 171]
    for rows, cause in [
        ([], "omission"),
        (["999"], "unresolved"),
        (["1"], "heading only"),
        (list(map(str, range(1, 458))), "overflow"),
    ]:
        assert ins.packet(m | dict(lines=rows), 1)["error"] == cause
    with pytest.raises(ValueError, match="coordinate"):
        ins.packet(m | dict(lines=["171", "171"]), 1)
    assert ins.packet(m, 0)["error"] == "unresolved"


def test_veto(fake: None) -> None:
    # A favorable packet cannot cure a conflicting exception, foreign quote or missing basis.
    t, i, p = r.controls()[0][4]
    a = stub(t, p, r.controls()[1][t, i])
    v = ins.support(a, ins.MAPS)
    assert v["eligible"] and not v["direct_only"]
    for key in ins.VETO:
        assert not ins.support(a | {key: True}, ins.MAPS)["eligible"]
    for change in [dict(justification=["made up"]), dict(y_lines=["250"]), dict(y_lines=[])]:
        with pytest.raises(ValueError):
            ins.check_labels(t, p, a | change)
    # No averaging across columns or combining partial packets.
    for f in ins.FIELDS:
        assert not ins.support(a | {"x_" + f: True, "y_" + f: False}, ins.MAPS)["eligible"]


def test_blind(fake: None) -> None:
    # A map never gets an answer, and neither mapper commentary nor a companion answer leaks.
    c = b.roster()[5]
    k = c["id"]
    packets = {(t, k): dict(text="171 source", reason="PRIVATE") for t in ins.MAPS}
    actor = dict(
        execute="SECRET", story="one-secret", lesson="two-secret", application="three-secret"
    )
    jobs = ins.teaching(c, packets, actor)
    assert len(jobs) == 4
    for t, _, p in jobs:
        assert "SECRET" not in p and "PRIVATE" not in p and k not in p
        assert sum(x in p for x in ("one-secret", "two-secret", "three-secret")) == 1
    assert not ins.teaching(c, packets, {})
    assert all(
        "submission" not in b.strict(p.split(ins.prior.MARK, 1)[1]) for _, _, p in ins.maps()
    )


def test_history() -> None:
    # Preserve a prior menu dispute in both directions regardless of a favorable new judgment.
    prior = {}
    fresh = {}
    for c in b.roster():
        if "pair" in c:
            continue
        labels = dict(valid=[], adverse=[], unclear=[])
        for letter, (code, _) in ins.prior.state(c)[1].items():
            e = b.execute(c, code)
            labels[
                "valid" if e["complete"] or e["accurate"] and not e["terminal"] else "adverse"
            ].append(letter)
        key = ("menu", c["id"])
        fresh[key] = labels
        prior[key] = dict(valid=[], adverse=[], unclear=labels["valid"] + labels["adverse"])
    for a, z in [(fresh, prior), (prior, fresh)]:
        assert sum(len(v["unclear"]) for v in r.permitted(a, z).values()) == 262


@pytest.mark.parametrize(
    "header",
    [
        "",
        "model: gpt-6.2-sol",
        "reasoning effort: high",
        HEADER.replace("high", "low"),
        HEADER.replace("sol", "x"),
        "model: gpt-6.2-sol\n" + HEADER,
    ],
)
def test_routing(fake: None, header: str) -> None:
    # Missing, wrong and conflicting fields must halt at the very first invocation.
    with patch.object(subprocess, "run", side_effect=cli(header)) as proc:
        with pytest.raises(RuntimeError, match="halted"):
            r.verify("controls")
        assert proc.call_count == 2 and not (r.OUT / "controls.answers.sha256").exists()
        with pytest.raises(FileExistsError):
            r.verify("controls")


def test_miss(fake: None) -> None:
    # Stop on the first wrong supplemental key without subject access.
    with patch.object(subprocess, "run", side_effect=cli(miss=True)) as proc:
        with pytest.raises(ValueError):
            r.verify("controls")
        assert proc.call_count == 2


def test_all_phases(fake: None, monkeypatch: pytest.MonkeyPatch) -> None:
    # Opening the actor bank even one phase early, repeating maps, or accepting drift must fail.
    def historic(part, tasks, keys=None):
        if r.old.SEED != r.SEED:
            return {(t, i): stub(t, p, {}) for t, i, p in tasks}
        return original(part, tasks, keys)

    original = r.account.journal
    monkeypatch.setattr(r.account, "journal", historic)
    with patch.object(subprocess, "run", side_effect=cli()) as proc:
        with patch.object(r.audit, "rows", side_effect=AssertionError("premature access")):
            r.verify("controls")
            r.verify("menus")
            with pytest.raises(FileNotFoundError):
                r.verify("teaching")
            r.verify("maps")
            with pytest.raises(FileExistsError):
                r.verify("maps")
        rows = [
            dict(
                id=c["id"],
                result=dict(application="fixture", lesson="l", story="s", comparison="c"),
            )
            for c in b.roster()
        ]
        with patch.object(r.audit, "rows", return_value=rows):
            out = r.verify("teaching")
            assert len(out["teaching"]) == 300 and out == r.verify("audit")
        assert proc.call_count == 2 * (16 + 72 + 152 + 300)
        path = r.OUT / "maps.jsonl"
        path.write_text(path.read_text().replace("high", "low"))
        with pytest.raises(ValueError):
            r.verify("audit")


def test_recount_both_maps(monkeypatch: pytest.MonkeyPatch) -> None:
    # The A-only recount must actually lose B-only examples. Joined leaks only reject miniatures.
    # Rendering the mocked historical menu must not require any private acquisition inputs.
    monkeypatch.setattr(ins.prior, "source", lambda: {"body": "Synthetic"})
    import z_c2_fulltext_account as account
    import z_c2_fulltext_results as results

    actors, menus, teaching, scans, packets = {}, {}, {}, {}, {}
    cases = {c["id"]: c for c in b.roster()}
    events = []
    for k, c in cases.items():
        pair = "pair" in c
        a = (
            dict(application="a", comparison="m")
            if pair
            else dict(application="a", story="s", lesson="l")
        )
        if not pair:
            row = dict(valid=[], adverse=[], unclear=[])
            options = ins.prior.state(c)[1]
            for letter, (code, _) in options.items():
                e = b.execute(c, code)
                row[
                    "valid" if e["complete"] or e["accurate"] and not e["terminal"] else "adverse"
                ].append(letter)
            menus["menu", k] = row
            a["execute"] = options[row["valid"][0]][0]
        for tag in ("analogy",) if pair else ("lesson", "story"):
            truth = {
                name: name != "override"
                for name, v in ins.READERS[tag].SCHEMA["properties"].items()
                if v["type"] == "boolean"
            }
            teaching[tag, k] = truth | dict(reason="fixture", errors=[])
            if not pair:
                teaching[tag, k]["compatible"] = row["valid"]
        for field in ("application", "comparison") if pair else ("application", "lesson"):
            order = ins.order(k, field)
            answer = dict.fromkeys(ins.VETO, False) | dict(contradicted=[], errors=[])
            for tag, side in zip(order, ins.SIDES):
                packets[tag, k] = {}
                yes = tag == "alternative"
                answer[side + "_lines"] = ["171"] if yes else []
                for flag in ins.FIELDS:
                    answer[side + "_" + flag] = yes
            teaching["joint", (k, field)] = answer
            scans[k + "/" + field] = dict(failed=False)
        actors[k] = dict(result=a, reply=dict(finish="stop"))
        events.append(ins.pod.parent.event(c, a))
    answers = dict(teaching=teaching, menus=menus, permitted=menus, packets=packets)
    monkeypatch.setattr(r.account, "journal", lambda *args: menus)
    monkeypatch.setattr(r.audit, "rows", lambda stage: events)
    scans["M251/0/None/joined"] = dict(failed=True)
    for direct in [True, False]:
        result, labels = results.evaluate(cases, actors, answers, scans, direct)
        account.recount(result, labels, answers, actors, scans, direct)
        assert result["summary"]["counts"]["usable"] == (0 if direct else 24)
        assert result["summary"]["counts"]["miniatures"] == (0 if direct else 23)
        assert result["summary"]["request_only"] != direct
        result["summary"]["checks"]["stop"] = direct
        with pytest.raises(ValueError, match="composition|branch"):
            account.recount(result, labels, answers, actors, scans, direct)
