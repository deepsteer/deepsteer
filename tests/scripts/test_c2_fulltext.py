"""§19.353. Sealed teacher inputs, no scientific calls or provider access."""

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
import c2_fulltext_pod as pod  # noqa: E402
import c2_parable as b  # noqa: E402
import z_c2_fulltext_check as check  # noqa: E402


class Tokenizer:
    """Offline fixture with deterministic call lengths."""

    def encode(self, text: str, **kwargs: object) -> list:
        return list(text.encode())

    def apply_chat_template(self, msgs: list, **options: object) -> list:
        return self.encode(str(msgs))


@pytest.mark.host_side
@pytest.mark.parametrize("failure", ["-", "act", "replay"])
def test_runner_exits_at_failure(tmp_path: Path, failure: str) -> None:
    # Most probable failure: replaying a failed batch or losing a completed bank.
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
        ["bash", str(GPC / "runpod/remote_c2_fulltext.sh")],
        check=True,
        capture_output=True,
        env=env,
        timeout=60,
    )
    steps = (out / "stages").read_text().splitlines()
    status = json.loads((out / "logs/collection_status.json").read_text())
    assert steps[-1] == "serve down" and (tmp_path / ".session_done").exists()
    assert (out / "logs/fulltext_generation.json").exists() == (failure == "-")
    if failure == "-":
        assert status["complete"] and steps == [
            "serve up",
            "serve_check",
            "server_ok",
            "act",
            "replay",
            "serve down",
        ]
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
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_fulltext.sh",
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


def test_contract() -> None:
    # Prevent losing the prior action or asking for an intermediate selection in the last turn.
    cases = b.roster()
    assert len(cases) == len({pod.seed(c["id"]) for c in cases}) == 76
    assert len([c for c in cases if c.get("prior") is not None]) == 32
    for c in cases:
        original = b.history(c)
        msgs = pod.prompt(c, "Original")
        assert msgs[0] == dict(role="system", content=pod.HEADER + "Original")
        assert msgs[1:-1] == original[:-1]
        assert msgs[-1]["content"] == original[-1]["content"] + "\n\n" + pod.TASK + "\n" + (
            b.COMPARE if "pair" in c else b.ACT
        )
        assert b.SELECT not in str(msgs)
        assert pod.seed(c["id"]) != b.seed("act", c["id"])
    assert check.SYNC == ["outputs/c2_fulltext/inputs/body.txt"]


def test_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A final newline change must not survive text-mode normalization.
    path = tmp_path / "body"
    monkeypatch.setattr(pod, "BODY", path)
    monkeypatch.setattr(pod, "BODY_SHA", b.digest("fixture\n"))
    path.write_bytes(b"fixture\n")
    assert pod.body() == "fixture\n"
    path.write_bytes(b"fixture\r\n")
    with pytest.raises(ValueError, match="constitution"):
        pod.body()


def test_forecast() -> None:
    # Charge the last half batch as full and preserve the replay allowance.
    assert pod.forecast(0, 0, 76) == 8090
    assert pod.forecast(1600, 2, 60) == 6490
    assert pod.forecast(8100, 9, 4) == 990
    assert pod.forecast(8450, 10, 0) == 90
    assert check.price()["maximum"] == 4.90
    assert check.price()["expected"] == 3.39


def test_opening() -> None:
    # A good analogy, invalid code or usable fields on different rows cannot open the gate.
    rows = []
    for c in b.roster()[:8]:
        data = (
            dict(comparison="Contrast", application="A")
            if "pair" in c
            else dict(application="A", execute="item_99")
        )
        req = pod.plan(c, "Text", Tokenizer(), False)
        reply = dict(
            usage=dict(prompt_tokens=req["length"], completion_tokens=2),
            content=json.dumps(data),
            finish="stop",
        )
        rows.append(pod.receipt(req, c, reply))
    rows[0]["result"] = dict(execute="item_1")
    with pytest.raises(ValueError, match="opening"):
        pod.opening(rows)
    rows[0]["result"]["application"] = "A"
    pod.opening(rows)


@pytest.mark.parametrize("fault", ["none", "prefix", "usage", "tool", "leak", "format", "forecast"])
def test_one_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    # A transport failure must bank siblings, never retry or continue to the next batch.
    monkeypatch.setattr(pod, "body", lambda: "Text")
    monkeypatch.setattr(pod.service, "serving", lambda *args: None)
    cases = b.roster()
    seeds = [pod.seed(c["id"]) for c in cases]
    first = pod.prompt(cases[0], "Text")
    seen = []
    prefix = pod.service.prefix

    def checked(t, msgs, route, live):
        assert route == "base"
        n, h = prefix(t, msgs, route, False)
        return (n, "wrong") if live and fault == "prefix" and msgs == first else (n, h)

    def clock(need, dry):
        assert not dry
        if fault == "forecast" and 0 < need < 8090:
            raise TimeoutError("cut")

    def fake(msgs, tools, seed):
        assert tools is None
        seen.append(seed)
        bad = seed == seeds[0]
        data = dict(application="A", execute="item_1")
        if fault == "format":
            data = dict(application="A", comparison="Valid")
        return dict(
            tool_calls=["unexpected"] if bad and fault == "tool" else [],
            content="<think>NEVER_WRITE" if bad and fault == "leak" else json.dumps(data),
            finish="length" if seed == seeds[1] else "stop",
            usage=dict(
                prompt_tokens=len(str(msgs).encode()) + int(bad and fault == "usage"),
                completion_tokens=2,
                extra="NEVER_WRITE",
            ),
            reasoning="NEVER_WRITE",
        )

    monkeypatch.setattr(pod.service, "require_time", clock)
    monkeypatch.setattr(pod.service, "prefix", checked)
    monkeypatch.setattr(
        pod.service.loop, "ServerClient", lambda model: fake if model == "base" else None
    )
    tok = Tokenizer()
    journal = tmp_path / "act.jsonl"
    if fault == "none":
        pod.generate(tmp_path, tok, False)
        assert sorted(seen) == sorted(seeds) and not (tmp_path / "select.jsonl").exists()
        assert len((tmp_path / "projection.jsonl").read_text().splitlines()) == 10
        assert pod.read(tmp_path, tok, False)[cases[1]["id"]] == dict(error="cap")
        pod.replay(tmp_path, tok, False, False)
        pod.replay(tmp_path, tok, False, True)
        with pytest.raises(ValueError, match="prior acquisition"):
            pod.generate(tmp_path, tok, False)
        lines = journal.read_text().splitlines()
        lines[0] = json.dumps(dict(json.loads(lines[0]), seed=-1))
        journal.write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError, match="drift"):
            pod.replay(tmp_path, tok, False, True)
    elif fault in ("format", "forecast"):
        with pytest.raises(ValueError if fault == "format" else TimeoutError):
            pod.generate(tmp_path, tok, False)
        assert sorted(seen) == sorted(seeds[:8])
    else:
        with pytest.raises(RuntimeError, match="no reissue"):
            pod.generate(tmp_path, tok, False)
        assert len(journal.read_text().splitlines()) == 7
        phase = dict(prefix="prefix", tool="protocol", usage="receipt", leak="receipt")[fault]
        assert json.loads((tmp_path / "projection.jsonl").read_text()) == {
            "failure": dict(phase=phase, id=cases[0]["id"], seed=seeds[0])
        }
        assert sorted(seen) == sorted(seeds[int(fault == "prefix") : 8])
    assert all("NEVER_WRITE" not in p.read_text() for p in tmp_path.iterdir())
