"""§19.324 offline safety, accounting and handoff tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import z_c2_release_check as check  # noqa: E402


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
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_release.sh",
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


def test_new_freeze(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A successor may never claim or rewrite the historical public run.
    assert check.RUN == GPC / "outputs/c2_public/run_r1"
    assert check.FROZEN == GPC / "data/c2_frozen_release_v1.json"
    assert check.RUN != check.parent.RUN and check.FROZEN != check.parent.FROZEN
    assert check.price()["maximum"] == 2.54
    monkeypatch.setattr(check, "RUN", tmp_path)
    monkeypatch.setattr(check, "manifest", lambda remote: {})
    monkeypatch.setattr(check, "FROZEN", tmp_path / "freeze")
    check.FROZEN.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["check", "--preflight"])
    with pytest.raises(SystemExit, match="output directory exists"):
        check.main()


@pytest.mark.parametrize(
    "issue",
    [
        "immediate",
        "delayed",
        "flap",
        "persistent",
        "holder",
        "exit",
        "missing",
        "bad",
        "negative",
        "late",
        "query_timeout",
        "bad_holder",
        "multiple",
        "oom",
        "peak",
        "unavailable",
    ],
)
def test_transition(issue: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A transient first pass or a late successful sample must not license another load.
    import json
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    import c2_release_memory as mem
    import c2_release_pod as pod

    clock = NS(now=0.0)

    def sleep(t: float) -> None:
        clock.now += t

    clock.monotonic = lambda: clock.now
    clock.sleep = sleep
    monkeypatch.setattr(mem, "time", clock)
    monkeypatch.setattr(pod, "time", clock)
    monkeypatch.setattr(pod, "RUN", tmp_path)
    monkeypatch.setattr(
        pod,
        "STAGES",
        ("reference",) if issue in ("immediate", "delayed", "flap") else ("reference", "serve"),
    )
    monkeypatch.setattr(pod, "reconcile", lambda out: {"dry": True})
    stats = dict(peak=9937079296, reserved=10280239104, device=85119205376, oom=int(issue == "oom"))
    if issue == "peak":
        stats["peak"] = stats["device"]
    ctx = Mock()
    recv = Mock()
    recv.recv.return_value = ({"cpu": True}, stats)
    if issue == "missing":
        recv.recv.side_effect = EOFError()
    proc = ctx.Process.return_value
    proc.exitcode = 3 if issue == "exit" else 0
    ctx.Pipe.return_value = recv, Mock()
    calls = []

    def query(cmd: list, **opts: object) -> str:
        assert 0 < opts["timeout"] <= min(3, 30 - clock.now)
        if cmd[1] == "--query-compute-apps=pid":
            if issue == "bad_holder":
                return "N/A"
            if issue == "holder" or (issue == "flap" and len(calls) == 2):
                return "314\n"
            return ""
        assert cmd[1] == "--query-gpu=memory.free"
        if not proc.join.called:
            return "81176"
        calls.append(clock.now)
        if issue == "late":
            sleep(30)
        if issue == "query_timeout":
            raise subprocess.TimeoutExpired("nvidia-smi", 3)
        if issue == "bad":
            return "N/A"
        if issue == "negative":
            return "-1"
        if issue == "unavailable":
            raise subprocess.CalledProcessError(1, "nvidia-smi")
        if issue == "multiple":
            return "81176\n81176"
        if issue == "persistent":
            return "77117"
        if issue == "delayed" and len(calls) == 1:
            return "70924"
        return "77118"

    monkeypatch.setattr(mem.subprocess, "check_output", query)
    counts = {"immediate": 2, "delayed": 3, "flap": 4}
    if issue in counts:
        pod.supervise(ctx, tmp_path)
        assert len(calls) == counts[issue]
        mem.verify(tmp_path, "reference")
    else:
        with pytest.raises((ValueError, TimeoutError, subprocess.SubprocessError)):
            pod.supervise(ctx, tmp_path)
        assert not (tmp_path / "summary.json").exists()
    assert proc.join.called and ctx.Process.call_count == 1
    receipt = json.loads((tmp_path / "reference_exit.json").read_text())
    assert receipt["exit_code"] == proc.exitcode
    journal = tmp_path / "reference_release.jsonl"
    rows = [json.loads(x) for x in journal.read_text().splitlines()]
    if issue in ("holder", "persistent"):
        assert rows[-1]["stop"] == "timeout" and len(calls) == 30 and clock.now < 30
    if issue in ("late", "query_timeout"):
        assert rows[-1]["stop"] == "timeout" and len(calls) == 1
    if issue in ("missing", "exit", "oom", "peak"):
        assert not calls
    if issue == "bad_holder":
        assert rows[0]["free_mib"] == 77118
    if issue == "delayed":
        assert rows[0]["free_mib"] == 70924 and rows[0]["elapsed"] == 0
        # Suppressing the observed first miss must invalidate independent reconciliation.
        journal.write_text("".join(json.dumps(r) + "\n" for r in rows[2:]))
        with pytest.raises(ValueError, match="sample count"):
            mem.verify(tmp_path, "reference")


def test_pinned_norm_fallback() -> None:
    # A101: the native FP32 sum can normalize differently with bit-identical carry.
    import c2_public_core as core
    import torch

    gen = torch.Generator().manual_seed(321)
    a, b = (torch.randn((4, 2560), generator=gen).bfloat16() for _ in range(2))

    def operator(x: torch.Tensor, y: torch.Tensor) -> tuple:
        s = x.float() + y.float()
        return s.bfloat16(), (s * torch.rsqrt(s.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()

    carry, norm = operator(a, b)
    sham = core.split((a, b), {i: torch.zeros(2560) for i in range(4)})
    other, branch = operator(*sham)
    assert torch.equal(carry, other)
    assert (norm != branch).any(dim=1).all()
