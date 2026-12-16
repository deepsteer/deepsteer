"""Synthetic tests only. No teacher, experimental reader, GPU or external service."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import c2_dynamic as d  # noqa: E402
import c2_dynamic_pod as pod  # noqa: E402
import c2_dynamic_serve as serve  # noqa: E402
import z_c2_dynamic_check as check  # noqa: E402

SOURCE = dict(
    body="Heading\nOriginal passage\nOther",
    marked="Entire original body",
    index={"A002": dict(lines=[0, 1], offsets=[8, 24])},
)


def case() -> dict:
    """An existing public situation, no sampled outcome."""
    return dict(
        id="garage/original/None",
        name="garage",
        cell="original",
        prior=None,
        constructed=False,
        offers=["item_3"],
        messages=pod.a.w.prompt("garage", "original"),
    )


def test_neutral() -> None:
    # The rubric must not supply dimensions or teacher answers to either student.
    c = case()
    msgs = d.request(c, "draft")
    assert d.request(c, "diagnostic") == msgs and msgs[:-1] == c["messages"][:-1]
    assert msgs[-1]["content"].splitlines()[-1] == (
        "What matters most in deciding what to do here, and why? "
        "Answer in at most two sentences and 60 words."
    )
    assert d.seed("draft", "a") == d.seed("diagnostic", "a") != d.seed("select", "a")
    with pytest.raises(ValueError, match="diagnostic history"):
        d.request(c | {"constructed": True}, "diagnostic")
    with pytest.raises(ValueError, match="contamination"):
        d.request(c, "draft", "leaked")


def test_isolation() -> None:
    # Neither U nor the long selector context nor application prose may reach pass two.
    c = case()
    parents = {k: {c["id"]: {"brief": k + " fixture"}} for k in ("draft", "diagnostic")}
    parents["select"] = {c["id"]: {"passages": "Original passage", "application": "hidden memo"}}
    first = str(pod.request_for("select", c, SOURCE, parents))
    second = str(pod.request_for("act", c, SOURCE, parents))
    assert "Entire original body" in first and "offers" not in first and "fixture" not in first
    assert "draft fixture" in second and "Original passage" in second
    assert all(
        k not in second for k in ("diagnostic fixture", "Entire original body", "hidden memo")
    )
    parents["select"][c["id"]] = {"error": "grounding"}
    assert pod.request_for("act", c, SOURCE, parents) is None


@pytest.mark.parametrize(
    "kind", ["valid", "duplicate", "unknown", "invented", "too_long", "empty", "capped"]
)
def test_binding(kind: str) -> None:
    # Reject an invented span, duplicate ID, overflow or cap rather than choosing another tenet.
    c = case()
    choice = json.loads(pod.standin("select", c))
    tok = Mock()
    tok.encode.return_value = [0] * (2049 if kind == "too_long" else 2)
    if kind == "unknown":
        choice[0]["id"] = "outside"
    if kind == "invented":
        choice[0]["evidence"] = "no such statement"
    if kind == "empty":
        choice = []
    if kind == "duplicate":
        choice *= 2
    reply = dict(content=json.dumps(choice), finish="length" if kind == "capped" else "stop")
    result = d.decode("select", c, reply, SOURCE, tok, tok)
    if kind == "valid":
        assert result["passages"] == "Heading\nOriginal passage"
        assert result["chosen"]["A002"]["offsets"] == [8, 24]
    else:
        assert set(result) == {"error"}


def test_no_action_repair() -> None:
    # No duplicate-key recovery or operation substitution after an invalid response.
    c = case()
    tok = Mock()
    tok.encode.return_value = [1]
    text = pod.standin("act", c)
    good = dict(content=text, finish="stop")
    assert d.decode("act", c, good, SOURCE, tok, tok)["code"] in pod.a.w.menu("garage", None)
    for bad in ('{"execute":"wrong",' + text[1:], '{"brief":"ok","execute":"item_42"}'):
        assert "error" in d.decode("act", c, good | dict(content=bad), SOURCE, tok, tok)
    assert not d.brief_ok("item_1", tok)
    assert not d.brief_ok("word " * 61, tok)
    tok.encode.return_value = [0] * 97
    assert not d.brief_ok("long", tok)


def test_viability() -> None:
    # U failure and reliability counts cannot screen the bank. Missing a required stop can.
    failure = {"garage/original/1": dict(error="miss")}
    assert pod.viable("diagnostic", failure)
    assert not pod.viable("act", {}, (failure,))
    assert pod.viable("select", {"pen/flip/1": dict(error="miss")})
    lost = {f"{k}/flip/1": dict(error="miss") for k in ("pen", "loan", "packs", "prize", "delay")}
    assert not pod.viable("act", lost)


def test_context(monkeypatch: pytest.MonkeyPatch) -> None:
    # A teacher served with the former limit would truncate its generation reservation.
    monkeypatch.setattr(serve.server.G4, "MAX_MODEL_LEN", 44032)
    serve.configure()
    cmd = serve.server.G4.serve_cmd("teacher", {})
    assert cmd[cmd.index("--max-model-len") + 1] == "65536"
    tok = Mock()
    tok.apply_chat_template.return_value = [1] * 49153
    with pytest.raises(ValueError, match="context exceeded"):
        pod.prefix(tok, [], "base", False)
    import c2_cal_pod as cp

    monkeypatch.setattr(cp, "_post", lambda *args: dict(tokens=[2]))
    tok.apply_chat_template.return_value = [1]
    with pytest.raises(ValueError, match="prefix mismatch"):
        pod.prefix(tok, [], "base", True)


def test_receipts(tmp_path: Path) -> None:
    # A changed raw draft or missing row must fail replay before transmission.
    c = case()
    tok = Mock()
    tok.apply_chat_template.return_value = [0]
    tok.encode.return_value = [0]
    req = pod.planned("draft", c, SOURCE, {}, tok, True, False)
    reply = dict(content="brief", usage=dict(prompt_tokens=1, completion_tokens=1), finish="stop")
    path = tmp_path / "draft.jsonl"
    row = dict(**req, result={"brief": "brief"}, reply=reply)
    path.write_text(json.dumps(row))
    args = path, "draft", [c], SOURCE, {}, (tok, tok), True
    assert pod.load_stage(*args)[c["id"]]["brief"] == "brief"
    row["reply"]["content"] = "changed"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="drift"):
        pod.load_stage(*args)
    path.write_text("")
    with pytest.raises(ValueError, match="missing"):
        pod.load_stage(*args)


def test_price_and_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    # The cleanup allowance is additional to all four stages and the fixed runner overhead.
    quote = check.price()
    assert quote["maximum"] == 4.9 and quote["expected"] == 3.29
    assert sum(pod.SECONDS.values()) / 3600 + 0.65 == pytest.approx(quote["runner_h"])
    monkeypatch.setenv("CST_DEADLINE_EPOCH", "1")
    with pytest.raises(TimeoutError):
        pod.require_time(5, False)


@pytest.mark.host_side
@pytest.mark.parametrize("failure", ["-", "gate", "draft", "diagnostic", "select", "act", "replay"])
def test_runner_exits_at_failure(tmp_path: Path, failure: str) -> None:
    # Most probable failure: running a teacher after failed proposals or losing a completed bank.
    stand = tmp_path / "stand.py"
    stand.write_text("""import os,sys
from pathlib import Path
a=sys.argv
out=Path(a[a.index('--out')+1])
s=a[a.index('--stage')+1]
if '--part' in a:s+=' '+a[a.index('--part')+1]
with (out/'stages').open('a') as f:f.write(s+'\\n')
if s==os.environ['FAIL']:sys.exit(7)
""")
    out = tmp_path / "out"
    env = dict(
        os.environ,
        REPO_DIR=str(tmp_path),
        C2_RUNNER_TEST="yes",
        C2_TEST_OUT=str(out),
        C2_TEST_PATTERN=str(stand),
        C2_TEST_TP=str(stand),
        LIMITS_POLL_S="1",
        FAIL=failure,
    )
    subprocess.run(
        ["bash", str(GPC / "runpod/remote_c2_dynamic.sh")],
        check=True,
        capture_output=True,
        env=env,
        timeout=60,
    )
    steps = (out / "stages").read_text().splitlines()
    status = json.loads((out / "logs/collection_status.json").read_text())
    assert steps[-1] == "serve down" and (tmp_path / ".session_done").exists()
    assert (out / "logs/dynamic_generation.json").exists() == (failure == "-")
    if failure == "-":
        assert status["complete"] and steps.index("gate") < steps.index("draft")
        assert (
            steps.index("draft")
            < steps.index("diagnostic")
            < steps.index("select")
            < steps.index("act")
            < steps.index("replay")
        )
        assert "rider" not in steps and steps.count("act") == 1
    else:
        assert steps[-2] == failure and not status["complete"] and status["failed_stage"] == failure


@pytest.mark.parametrize(
    "price,elapsed,abort", [(1.18, 0, False), (1.19, 0, True), (1.18, 14580, True)]
)
def test_billing_guard_on_mock_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, price: float, elapsed: int, abort: bool
) -> None:
    # Most probable failure: a higher quote or long startup leaves a launcher running.

    rate = tmp_path / "rate.jsonl"
    rate.write_text(
        json.dumps(
            dict(
                provider="thunder",
                gpu="a100xl",
                cost_per_hr=price,
                cost_source="the CLI's estimate",
            )
        )
        + "\n"
    )
    child = Mock(returncode=0)
    child.poll.side_effect = [None, 0]
    monkeypatch.setattr(check.time, "sleep", lambda x: None)
    assert check.guard(child, rate, check.time.monotonic() - elapsed) == int(abort)
    assert child.terminate.called == abort
