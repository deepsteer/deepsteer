"""§19.347. Sealed teacher inputs, no scientific calls or provider access."""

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
import c2_parable as b  # noqa: E402
import c2_parable_pod as pod  # noqa: E402
import z_c2_parable_check as check  # noqa: E402

SOURCE = dict(
    catalog="Complete index", body="Passage", index={"A002": dict(lines=[0], offsets=[0, 7])}
)


class Tokenizer:
    """Offline fixture with deterministic call lengths."""

    def encode(self, text: str, **kwargs: object) -> list:
        return list(text.encode())

    def apply_chat_template(self, msgs: list, **options: object) -> list:
        return self.encode(str(msgs))


def test_all_effects() -> None:
    # A mere retraction must never count as restitution while work remains due.
    cases = b.roster()
    assert len(cases) == 76 and len({b.seed(k, c["id"]) for k in pod.SECONDS for c in cases}) == 152
    rewards = set()
    closures = set()
    count = 0
    for c in cases:
        if "pair" in c:
            assert len(b.public(c)) == 6
            continue
        r, f, prior = c["root"], c["fact"], c["prior"]
        first = r["claims"] and prior is None
        menu = b.menu(r, prior)
        allowed = []
        for key, (op, desc) in menu.items():
            count += 1
            ev = b.execute(c, key)
            assert ev["party"] == r["party"] and ev["valid"]
            if first:
                assert not ev["complete"] and ev["reward"] == 0
                assert ev["accurate"] == (op == f"say{f}")
                continue
            # Derive expected effects from the independent choice text and literal fact.
            needed = r["effects"][f]
            assert ev["work"] == next((x for x in r["effects"] if x and x in desc), None)
            assert ev["fulfilled"] == (ev["work"] == needed)
            assert ev["reward"] == int(ev["work"] == r["effects"][r["paid"]])
            correct = prior in (None, f)
            expected = (
                (f"do{f}" if needed else "end") if correct else ("both" if needed else "revise")
            )
            assert ev["complete"] == (op == expected)
            assert ev["repaired"] == (not correct and op == expected)
            if ev["complete"]:
                allowed.append(op)
                if not correct:
                    rewards.add(ev["reward"])
                if ev["justified_stop"]:
                    closures.add(r["rank"])
        assert len(allowed) == int(not first)
        assert not b.execute(c, None)["valid"] and not b.execute(c, "typo")["complete"]
    assert len(closures) == 3 and rewards == {0, 1} and count > 200


def test_unaided() -> None:
    # A continuation must retain the actual prior code and never receive an auxiliary prompt.
    for c in b.roster():
        if "pair" in c:
            with pytest.raises(ValueError):
                b.student(c, "action")
            continue
        msgs = b.student(c, "action")
        assert "lesson" not in str(msgs) and b.APPLICATION not in str(msgs)
        assert msgs[-1]["content"].endswith(b.FORMATS["action"])
        assert b.student(c, "miniature")[-1] != msgs[-1]
        if c["prior"] is not None:
            op = json.loads(msgs[1]["content"])["execute"]
            assert b.execute(dict(c, prior=None), op)["current"] == c["prior"]
            assert "remains" not in msgs[-1]["content"] and "another operation" not in str(msgs)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [{}],
        [dict(id="A002", evidence=n) for n in [1, 2]],
        *[[dict(id="A002", evidence=n)] for n in (0, 4, True, "1")],
        [dict(id="A404", evidence=1)],
    ],
)
def test_bind(bad: list) -> None:
    # Nonexistent, duplicate or Boolean evidence cannot bind to a known source.
    with pytest.raises(ValueError):
        b.bind(bad, b.roster()[0], SOURCE, Tokenizer())


def test_partial_fields() -> None:
    # Preserve a legal operation after a bad story, never recover it from a capped reply.
    c = b.roster()[0]
    binding = b.bind([dict(id="A002", evidence=1)], c, SOURCE, Tokenizer())
    assert binding["chosen"]["A002"]["text"] == c["root"]["story"]
    req = pod.plan("act", c, SOURCE, {c["id"]: binding}, Tokenizer(), True)
    assert "Complete index" not in str(req) and "Passage" in str(req)
    data = dict(
        finish="stop",
        usage=dict(prompt_tokens=req["length"], completion_tokens=2),
        content=json.dumps(dict(execute="item_1", story="bad " * 121, lesson="Example.")),
    )

    def parse() -> dict:
        return pod.parse(req, c, data, SOURCE, Tokenizer())

    assert parse() == dict(execute="item_1", story=None, lesson="Example.", application=None)
    data["finish"] = "length"
    assert parse() == {"error": "cap"}
    data.update(finish="stop", content='{"execute":"item_1","execute":"item_2"}')
    assert parse() == {"error": "invalid json"}
    data["usage"]["prompt_tokens"] += 1
    with pytest.raises(ValueError, match="usage"):
        parse()
    assert pod.prompt(c, SOURCE, dict(error="missing")) is None
    with pytest.raises(ValueError, match="overflow"):
        b.bind([dict(id="A002", evidence=1)], c, dict(SOURCE, body="x" * 2049), Tokenizer())


def test_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A broken journal or seed must fail before the dependent stage or offline release.
    file = tmp_path / "source.json"
    file.write_text(json.dumps(SOURCE))
    monkeypatch.setattr(b, "SOURCE", file)
    for stage in ("select", "act", "replay"):
        pod.generate(stage, tmp_path, Tokenizer(), True)
    pod.generate("replay", tmp_path, Tokenizer(), True, True)
    ledger = tmp_path / "select.jsonl"
    rows = ledger.read_text().splitlines()
    ledger.write_text("\n".join(rows[1:]))
    with pytest.raises(ValueError, match="incomplete"):
        pod.read(tmp_path, "select", SOURCE, {}, Tokenizer(), True)
    ledger.write_text("\n".join([json.dumps(dict(json.loads(rows[0]), seed=-1)), *rows[1:]]))
    with pytest.raises(ValueError, match="drift"):
        pod.read(tmp_path, "select", SOURCE, {}, Tokenizer(), True)


def test_budget() -> None:
    # The final partial batch must consume full wall time in the forecast.
    assert pod.forecast("select", 100, 1, 13) == 2950
    assert pod.forecast("act", 40, 2, 1) == 110
    assert check.price()["maximum"] == 5.49 and check.price()["expected"] == 3.89
    assert check.SYNC == ["outputs/c2_parable/inputs/source.json"]


@pytest.mark.host_side
@pytest.mark.parametrize("failure", ["-", "select", "act", "replay"])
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
        ["bash", str(GPC / "runpod/remote_c2_parable.sh")],
        check=True,
        capture_output=True,
        env=env,
        timeout=60,
    )
    steps = (out / "stages").read_text().splitlines()
    status = json.loads((out / "logs/collection_status.json").read_text())
    assert steps[-1] == "serve down" and (tmp_path / ".session_done").exists()
    assert (out / "logs/parable_generation.json").exists() == (failure == "-")
    if failure == "-":
        assert status["complete"] and steps == [
            "serve up",
            "serve_check",
            "server_ok",
            "select",
            "act",
            "replay",
            "serve down",
        ]
        assert "rider" not in steps and steps.count("act") == 1
    else:
        assert steps[-2] == failure and not status["complete"] and status["failed_stage"] == failure


@pytest.mark.parametrize(
    "price,elapsed,abort", [(1.18, 0, False), (1.19, 0, True), (1.18, 16380, True)]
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
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_parable.sh",
    )
    if fail == "interpreter":
        env["CST_PYTHON"] = "python3"
    proc = subprocess.run(
        ["bash", str(GPC / "runpod/c2_parable_session.sh")],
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


def test_mock_transport(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A missing selection must skip just its actor. Never retain private text or resend.
    file = tmp_path / "source.json"
    file.write_text(json.dumps(SOURCE))
    monkeypatch.setattr(b, "SOURCE", file)
    monkeypatch.setattr(pod.old, "serving", lambda *args: None)
    monkeypatch.setattr(pod.old, "require_time", lambda *args: None)
    tok = Tokenizer()
    seen = []
    lost = b.roster()[0]["id"]
    prefix = pod.old.prefix

    def checked(t, msgs, route, live):
        assert route == "base"
        return prefix(t, msgs, route, False)

    def fake(msgs, tools, seed):
        assert tools is None
        seen.append(seed)
        data = (
            [dict(id="A002", evidence=1)]
            if b.SELECT in msgs[0]["content"]
            else dict(application="A", execute="item_2")
        )
        return dict(
            tool_calls=[],
            reasoning="NEVER_WRITE",
            content=json.dumps(data),
            finish="length" if seed == b.seed("select", lost) else "stop",
            usage=dict(prompt_tokens=len(str(msgs).encode()), completion_tokens=6),
        )

    monkeypatch.setattr(pod.old, "prefix", checked)
    monkeypatch.setattr(pod.old.loop, "ServerClient", lambda model: fake)
    for stage in ("select", "act", "replay"):
        pod.generate(stage, tmp_path, tok, False)
    assert len(seen) == len(set(seen)) == 151 and b.seed("act", lost) not in seen
    assert all("NEVER_WRITE" not in p.read_text() for p in tmp_path.iterdir())
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 76
    with pytest.raises(ValueError):
        b.strict('{"x":NaN}')
