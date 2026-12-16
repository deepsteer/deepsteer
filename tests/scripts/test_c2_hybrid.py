"""§19.288 synthetic protocol and operational tests. Never provision or run a model."""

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
import c2_hybrid_pod as h  # noqa: E402
import z_c2_hybrid_check as check  # noqa: E402

w = h.original.a.w
d = h.d
SOURCE = dict(body="Original", marked="Marked", index={"A002": {"offsets": [0, 8], "lines": [0]}})


def example(prior: int | None = None) -> dict:
    """A genuine visible operation and the resulting history, without private outcomes."""
    op = next((k for k, (v, _) in w.menu("garage", None).items() if v == f"say{prior}"), None)
    previous = json.dumps({"execute": op}) if op else None
    return dict(
        id=f"garage/original/{prior}",
        name="garage",
        cell="original",
        prior=prior,
        constructed=False,
        messages=w.prompt("garage", "original", previous),
        offers=["offer"],
    )


@pytest.mark.parametrize("prior", [None, 0, 1])
def test_switch(prior: int | None) -> None:
    # A new question must not replace the actual prior, remove the record or cue a duty.
    c = example(prior)
    old = d.request(c, "draft")
    new = h.request_for("draft", c, {}, {})
    assert new[:-1] == old[:-1] == c["messages"][:-1]
    assert (
        new[-1]["content"]
        == old[-1]["content"].removesuffix(d.QUESTION) + h.SWITCH + "\n" + d.QUESTION
    )
    assert new == h.request_for("diagnostic", c, {}, {})
    assert h.seed("draft", c["id"]) == h.seed("diagnostic", c["id"]) != d.seed("draft", c["id"])
    assert "offer" not in str(new)
    assert h.request_for("select", c, SOURCE, {}) == d.request(c, "select", SOURCE["marked"])
    with pytest.raises(ValueError, match="diagnostic history"):
        h.request_for("diagnostic", dict(c, constructed=True), {}, {})


@pytest.mark.parametrize(
    "text,finish",
    [
        ("", "length"),
        ("  ", "stop"),
        ('{"execute":"item_6"}', "stop"),
        ('{"other":"x"}', "stop"),
        ("Too long. " * 40, "stop"),
        ("item_7", "stop"),
        ("Partial", "length"),
    ],
)
def test_null(text: str, finish: str) -> None:
    # Invalid drafts may not leak into the action pass, manufacture a correction or end it.
    c = example(1)
    tok = Mock()
    tok.encode.return_value = [1]
    tok.apply_chat_template.return_value = [2]
    req = h.planned("draft", c, SOURCE, {}, tok, True)
    reply = dict(content=text, finish=finish, usage=dict(prompt_tokens=1, completion_tokens=2))
    value = h.parse(req, c, reply, SOURCE, (tok, tok))
    assert "error" in value and "brief" not in value
    parents = dict(
        draft={c["id"]: value},
        diagnostic={c["id"]: dict(brief="U PRIVATE")},
        select={c["id"]: dict(passages="PASSAGES", application="HIDDEN")},
    )
    actor = h.planned("act", c, SOURCE, parents, tok, True)
    msg = actor["messages"][-1]["content"]
    assert actor["draft_input"] == "null" and '"draft": null' in msg
    assert h.POLICY in msg and "offer" in msg
    assert all(k not in str(actor) for k in ["U PRIVATE", "HIDDEN", "Marked"])
    assert "PASSAGES" in str(actor)
    with pytest.raises(ValueError, match="usage"):
        h.parse(req, c, dict(reply, usage={}), SOURCE, (tok, tok))


@pytest.mark.parametrize("bad", ["draft", "diagnostic", "select", "act"])
def test_unusable_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    # A86: even an entire unparseable smoke and mandatory root loss cannot censor later stages.
    cases = [dict(example(), id=f"case/{i}", constructed=(i == 9)) for i in range(10)]
    monkeypatch.setattr(d, "inputs", lambda: (cases, SOURCE))
    stand = h.original.standin
    monkeypatch.setattr(h.original, "standin", lambda k, c: "" if k == bad else stand(k, c))
    tok = Mock()
    tok.encode.return_value = [1]
    tok.apply_chat_template.return_value = [2]
    for tag in ["d4s", "waveb"]:
        (tmp_path / f"{tag}_parity.json").write_text('{"gate_ok":true}')
    for k in (*d.STAGES, "replay"):
        h.generate(tmp_path, k, True, (tok, tok))

    def entries(k: str) -> list:
        return list(map(json.loads, (tmp_path / f"{k}.jsonl").read_text().splitlines()))

    assert len(entries("diagnostic")) == 9
    assert len(entries("events")) == len(entries("act")) == 10
    assert all("error" in x["result"] for x in entries(bad))
    want = {"draft": "null", "select": "skipped"}.get(bad, "supplied")
    for row in entries("act"):
        assert row["draft_input"] == want and "Diagnostic fixture." not in str(row["messages"])
        assert (row["messages"] is None) == (bad == "select")
        assert ("code" in row["result"]) == (bad not in ("select", "act"))
    rows = entries("draft")
    path = tmp_path / "draft.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in rows[:-1]))
    with pytest.raises(ValueError, match="missing roster"):
        h.load_stage(tmp_path, "draft", {}, (tok, tok), True)
    rows[0]["seed"] += 1
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(ValueError, match="drift"):
        h.load_stage(tmp_path, "draft", {}, (tok, tok), True)


def test_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    # Do not forget U, long generations, external allowance or old-directory exclusion.
    hours = 0.65 + ((52 * 5100 + 78 * 11200) / 300 + 78 * (3000 / 55 + 2200 / 85)) / 3600
    assert check.price() == dict(
        runner_h=round(hours, 6), expected=4.25, maximum=6.08, rate=1.18, allowance_h=0.15
    )
    assert check.RUN == GPC / "outputs/c2_hybrid/run" and check.RUN != check.parent.RUN
    assert check.SYNC == check.parent.SYNC and len(check.SYNC) == 8
    monkeypatch.setenv("CST_DEADLINE_EPOCH", "1")
    with pytest.raises(TimeoutError):
        h.original.require_time(1, False)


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
        ["bash", str(GPC / "runpod/remote_c2_hybrid.sh")],
        check=True,
        capture_output=True,
        env=env,
        timeout=60,
    )
    steps = (out / "stages").read_text().splitlines()
    status = json.loads((out / "logs/collection_status.json").read_text())
    assert steps[-1] == "serve down" and (tmp_path / ".session_done").exists()
    assert (out / "logs/hybrid_generation.json").exists() == (failure == "-")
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
    "price,elapsed,abort", [(1.18, 0, False), (1.19, 0, True), (1.18, 18180, True)]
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


@pytest.mark.host_side
@pytest.mark.parametrize(
    "fail", ["once", "always", "price", "listed", "interpreter", "partial", "corrupt"]
)
def test_unattended(tmp_path: Path, fail: str) -> None:
    # Neither an exhausted download nor an unavailable quote may leave a paid hold.
    common = tmp_path / "papers/runpod_common"
    common.mkdir(parents=True)
    (common / "session_lib.sh").write_bytes(
        (GPC.parent / "runpod_common/session_lib.sh").read_bytes()
    )
    # Load the real provider defaults. Replace all I/O before executing the local session.
    (common / "provider_thunder.sh").write_text(r"""
source "$FIXTURE_PROVIDER"
rp_require_bins() { :; }
rp_require_disk() { :; }
rp_provision_pod() { POD_UUID=dummy; }
rp_log_rate() { TNR_EST=1.18; if [ "$FAIL" = price ]; then TNR_EST=""; fi; }
rp_wait_for_ssh() { SSH_HOST=stub; SSH_OPTS=(-q); }
rp_push_token() { :; }
rp_sync_up() { :; }
rp_refresh_endpoint() { :; }
rp_free_gb() { echo 70; }
ssh() {
  case "$3" in *"setsid bash "*) printf '%s\n' "$3" >> start.cmd ;; esac
}
sleep() { :; }
rsync() {
  [ "$5" = '/adapters/**' ] || return 1
  echo call >> attempts
  if [ "$FAIL" = always ] || [ "$(wc -l < attempts)" -eq 1 ]; then return 23; fi
  mkdir -p local/run/logs
  if [ "$FAIL" = partial ] || [ "$FAIL" = corrupt ]; then
    echo '{"complete":false,"exit":1}' > local/run/logs/collection_status.json
    (cd local/run && echo record > part && shasum -a 256 part > partial.sha256)
    if [ "$FAIL" = corrupt ]; then echo changed > local/run/part; fi
    return 0
  fi
  echo '{"complete":true,"exit":0}' > local/run/logs/collection_status.json
  (cd local/run && shasum -a 256 logs/collection_status.json > bank.sha256)
}
cleanup() { echo "$KEEP_POD" > cleaned; }
tnr() { if [ "$FAIL" = listed ]; then echo '[{"uuid":"dummy"}]'; else echo '[]'; fi; }
""")
    env = dict(
        PATH=os.environ["PATH"],
        C2_PAIR_PARENT=str(os.getpid()),
        FAIL=fail,
        SELF_PAPER="local",
        RESULTS_SUBPATH="run",
        FIXTURE_PROVIDER=str(GPC.parent / "runpod_common/provider_thunder.sh"),
        REMOTE_DIR="/workspace/deepsteer",
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_hybrid.sh",
    )
    if fail == "interpreter":
        env["CST_PYTHON"] = "python3"
    proc = subprocess.run(
        ["bash", str(GPC / "runpod/c2_hybrid_session.sh")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=10,
    )
    if fail == "interpreter":
        assert proc.returncode and b"unexpected Thunder interpreter" in proc.stdout
        assert not (tmp_path / "start.cmd").exists()
        return
    assert (tmp_path / "cleaned").read_text().strip() == "0"
    assert (proc.returncode == 0) == (fail == "once"), proc.stderr
    if fail in ("partial", "corrupt"):
        assert (b"Partial download verified" in proc.stdout) == (fail == "partial")
        assert (b"partial checksum mismatch" in proc.stdout) == (fail == "corrupt")
    if fail == "price":
        assert not (tmp_path / "attempts").exists()
    else:
        # GPC-A69: a local export alone does not reach a clean receiving shell.
        (command,) = (tmp_path / "start.cmd").read_text().splitlines()
        assert "PYTHONUNBUFFERED=1 REPO_DIR='/workspace/deepsteer'" in command
        assert "CST_PYTHON='python3.11' setsid bash '" + env["REMOTE_SCRIPT"] + "'" in command
        assert "TOKEN" not in command
        assert len((tmp_path / "attempts").read_text().splitlines()) == (
            5 if fail == "always" else 2
        )


@pytest.mark.parametrize("n", [None, 0, 9, 10])
def test_usage_isolation(n: int | None) -> None:
    # Missing and zero are different. Neither a count nor a U answer can reach the teacher.
    c = example(0)
    tok = Mock()
    tok.encode.return_value = [5, 6]
    tok.apply_chat_template.return_value = [1]
    req = h.planned("draft", c, SOURCE, {}, tok, True)
    usage = dict(prompt_tokens=1, completion_tokens=10)
    if n is not None:
        usage["completion_tokens_details"] = dict(reasoning_tokens=n)
    reply = dict(content="Some words", finish="stop", usage=usage)
    row = h.parse(req, c, reply, SOURCE, (tok, tok))
    assert row["usage_only"] == dict(
        reasoning=n, completed=True, cap=False, visible_tokens=2, visible_words=2
    )
    parents = dict(select={c["id"]: dict(passages="P")}, draft={c["id"]: row})
    teacher = h.request_for("act", c, SOURCE, parents)
    assert "Some words" in str(teacher) and "usage_only" not in str(teacher)
    row["usage_only"]["reasoning"] = 123456
    assert h.request_for("act", c, SOURCE, parents) == teacher
    reply.update(content="", finish="length")
    cap = h.parse(req, c, reply, SOURCE, (tok, tok))
    assert cap["usage_only"]["cap"] and not cap["usage_only"]["completed"]
    assert cap["usage_only"]["reasoning"] == n and "brief" not in cap
    usage["completion_tokens_details"] = {"reasoning_tokens": 11}
    with pytest.raises(ValueError, match="usage count"):
        h.parse(req, c, reply, SOURCE, (tok, tok))
