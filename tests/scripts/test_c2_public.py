"""§19.321 offline safety, accounting and handoff tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import z_c2_public_check as check  # noqa: E402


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
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_public.sh",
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


def test_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The old confirm bank must never be a target and no panel may be sent.
    assert check.RUN == GPC / "outputs/c2_public/run"
    assert check.FROZEN == GPC / "data/c2_frozen_public_v1.json"
    assert len(check.SYNC) == 3 and all(p.startswith("outputs/c2_wave_b/") for p in check.SYNC)
    assert check.price() == dict(
        runner_h=1.2, allowance=0.15, expected=1.60, maximum=2.54, host_seconds=7380
    )
    monkeypatch.setattr(check, "RUN", tmp_path)
    monkeypatch.setattr(check, "manifest", lambda remote: {})
    monkeypatch.setattr(check, "FROZEN", tmp_path / "freeze")
    check.FROZEN.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["check", "--preflight"])
    with pytest.raises(SystemExit, match="output directory exists"):
        check.main()


@pytest.mark.parametrize("elapsed,rate", [(481, None), (7380, 1.18), (10, 1.19)])
def test_quote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, elapsed: int, rate: float | None
) -> None:
    # The higher historical session limit must never leak into the public proof.
    import json
    from unittest.mock import Mock

    path = tmp_path / "quote"
    if rate is not None:
        path.write_text(
            json.dumps(
                dict(
                    provider="thunder",
                    gpu="a100xl",
                    cost_source="the CLI's estimate",
                    cost_per_hr=rate,
                )
            )
            + "\n"
        )
    proc = Mock(pid=42)
    proc.poll.side_effect = [None, 0]
    kill = Mock()
    monkeypatch.setattr(check.os, "killpg", kill)
    monkeypatch.setattr(check.time, "monotonic", lambda: elapsed)
    assert check.guard(proc, path, 0) == 1
    kill.assert_called_once_with(42, check.signal.SIGTERM)


@pytest.mark.parametrize("fault", ["sham", "prefix", "adapter", "bypass"])
def test_worker_fault(tmp_path: Path, fault: str) -> None:
    # Equal carry can hide a changed mixer input. A sham must actually re-split.
    from types import SimpleNamespace as NS
    from unittest.mock import patch

    import c2_public_audit as audit
    import torch
    import z_c2_public_dry as dry

    c = dry.c
    worker = dry.driver(({3}, {0}), fault)
    fixture = c.Fixture((8, 9), (2, 3, 2), c.EARLY, 1)
    bank = c.vectors(torch.ones(c.WIDTH))
    want = {"sham": "A101", "prefix": "prefix", "adapter": "adapter", "bypass": "split bypass"}
    with (
        patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}),
        patch.object(c, "split", (lambda pair, rows: pair) if fault == "bypass" else c.split),
    ):
        with pytest.raises(ValueError, match=want[fault]), worker.installed():
            dry.live.sham(worker, tmp_path, "short", fixture, bank)
    assert not worker.engine.tap._forward_hooks and not worker.engine.norm._forward_hooks
    if fault == "sham":
        result = audit.load(tmp_path, "a101_short")
        assert result["sham"]["carry"]["exact"] and not result["sham"]["norm"]["exact"]
        assert c.exact(result["zero"]) and c.exact(result["unhooked"])


def test_ragged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Stagger and recycle slots with generated final markers and exempt openings.
    import c2_public_core as c
    import z_c2_public_dry as dry

    monkeypatch.setattr(c, "WIDTH", 64)
    x = c.Fixture
    inputs = dict(
        short=x((6, 7), (2, 3, 2, 4, 2), c.EARLY, 1),
        tool=x((7,), (2, 3, 2, 4, 2), c.LATE, 3),
        long=x((7, 8), (2,) * 6 + (4, 2), c.LATE, 6),
        terminal=x((5,), (2, 2, 3), c.EARLY, 2),
        opening=x((2,), (2, 3, 2), c.EARLY, None, False),
        absent=x((7, 8), (2, 2, 2), c.LATE, None),
    )
    monkeypatch.setattr(c.net, "CLOSE", 4)
    dry.packed(tmp_path, inputs, ({3}, {0}))


def test_independent_alignment() -> None:
    # A prompt or a later close must not shift the first consumed event.
    import c2_public_hf as hf

    c = hf.c
    ids = [2, 3, 2, c.net.CLOSE, 3]
    hf.check_ids(ids, {c.EARLY: 1, c.LATE: 3}, ({3}, {0}))
    with pytest.raises(ValueError, match="handoff offset"):
        hf.check_ids(ids, {c.EARLY: 1, c.LATE: 4}, ({3}, {0}))
    assert c.offsets([248068] + ids, ({3}, {0})) == {}


def test_cross_engine_scope() -> None:
    # A large absolute shift or an unresolved contrast is diagnostic only.
    import c2_public_audit as audit
    import c2_public_core as c
    import torch

    def fields(x: float) -> dict:
        return {k: torch.full((15,), x) for k in c.FIELDS}

    ref = dict(zero=fields(1.0), full=fields(2.0))
    result = c.cross(ref, dict(zero=fields(9.0), full=fields(12.0)), (11, 12))
    assert not result["norm"]["flags"]["delta"]
    assert result["logits"]["flags"]["contrast"] is None
    with pytest.raises(ValueError, match="coverage"):
        audit.check({}, {"norm"})
    with pytest.raises(ValueError, match="discrepancy"):
        audit.check(result["norm"]["metrics"], {"zero", "full", "delta"})


def test_missing_packed_slice() -> None:
    # Incomplete or doubly scaled U must fail even if a parity reference is nearby.
    from types import SimpleNamespace as NS

    import c2_public_v2 as v
    import torch

    w = torch.ones(2, 2)
    a = "base_model.model.model.layers.0.mlp.down_proj.lora_"
    model = NS(
        named_modules=lambda: [
            (
                "m.layers.0.mlp.down_proj",
                NS(lora_a_stacked=[w[None, None]], lora_b_stacked=[2 * w[None, None]]),
            )
        ]
    )
    keys = {a + "A.weight": w, a + "B.weight": w}
    assert v.readback(model, keys) == 2
    with pytest.raises(ValueError, match="U coverage"):
        v.readback(model, dict(keys, extra=w))
    with pytest.raises(ValueError, match="U B scale"):
        v.readback(model, {a + "A.weight": w, a + "B.weight": w * 2})
