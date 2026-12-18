"""§19.326 offline safety, accounting and handoff tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import z_c2_residual_check as check  # noqa: E402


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
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_residual.sh",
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
    assert check.RUN == GPC / "outputs/c2_public/run_r2"
    assert check.FROZEN == GPC / "data/c2_frozen_residual_v1.json"
    assert check.RUN != check.parent.RUN and check.FROZEN != check.parent.FROZEN
    assert check.price()["maximum"] == 2.54
    monkeypatch.setattr(check, "RUN", tmp_path)
    monkeypatch.setattr(check, "manifest", lambda remote: {})
    monkeypatch.setattr(check, "FROZEN", tmp_path / "freeze")
    check.FROZEN.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["check", "--preflight"])
    with pytest.raises(SystemExit, match="output directory exists"):
        check.main()


def test_integer_oracle() -> None:
    # Asymmetry at powers of two and the finite overflow edge must not lose a legal bit.
    import torch
    import z_c2_residual_verify as verify

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        assert verify.boundaries() == dict(
            encodings=65280, directions=2, checks=522240, ties_retained=64766, ties_rejected=64768
        )
        sample = verify.doses()
        assert sample["new_zero_changes"] == 0 and min(sample["old_zero_changes"]) > 0
        assert all(n > 0 for n in sample["active_clips"].values())
    finally:
        torch.set_num_threads(threads)


def test_zero_cancellation() -> None:
    # Cover both zero signs, all finite magnitudes, small residuals and exact cancellation.
    import c2_residual_math as op
    import torch

    codes = torch.arange(32640, dtype=torch.int32)
    all_bits = torch.cat([codes, codes + 32768]).short().view(torch.bfloat16)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        a = all_bits.repeat(4, 1)
        b = torch.stack(
            (
                -all_bits,
                torch.zeros_like(all_bits),
                (-all_bits.float() / 1024).bfloat16(),
                (-all_bits.float() / 2**19).bfloat16(),
            )
        )
        x, y, n, k = op.split((a, b), dict.fromkeys(range(4), torch.zeros(len(all_bits))))
        assert n == 261120 and k == 0
        assert torch.equal(x.float() + y.float(), a.float() + b.float())
        assert torch.equal(x + y, a + b)
        assert (y[2] != 0).any()
        assert not (x[0] != 0).any()
    finally:
        torch.set_num_threads(threads)


def test_fractional_clip() -> None:
    # A smaller target binade may accept only part of r. Reject discarding all of it.
    import c2_residual_math as op
    import torch

    a = torch.tensor([[4.0, 4.0, 4.0, 4.0]], dtype=torch.bfloat16)
    b = torch.tensor([[2.0**-7, -(2.0**-7), 2.0**-7, -(2.0**-7)]], dtype=torch.bfloat16)
    x, y, n, k = op.split((a, b), {0: torch.tensor([-3.0, -3.0, 0.0, 0.0])})
    assert (n, k) == (4, 2)
    assert x.tolist() == [[1.0, 1.0, 4.0, 4.0]]
    assert y.tolist() == [[2.0**-8, -(2.0**-9), 2.0**-7, -(2.0**-7)]]
    with pytest.raises(ValueError, match="not nearest"):
        op.check(b[0, :2].float(), x[0, :2], y[0, :2] * 0)
    with pytest.raises(ValueError, match="compatible remainder"):
        op.check(b[0, 2:].float(), x[0, 2:], y[0, 2:] * 0)
    with pytest.raises(ValueError, match="target carry"):
        op.check(b[0].float(), x[0], b[0])


def test_invalid_doses() -> None:
    # Nonfinite data and overflow must never produce a successful pulse.
    import c2_residual_math as op
    import torch

    maxval = torch.finfo(torch.bfloat16).max
    a = torch.tensor([[maxval]], dtype=torch.bfloat16)
    for val in (maxval, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            op.split((a, a * 0), {0: torch.tensor([val])})
    with pytest.raises(ValueError):
        op.split((a, a), {0: torch.zeros(1)})


@pytest.mark.parametrize("bad", ["none", "drop", "wrong", "neighbor", "late_norm"])
def test_live_callbacks(tmp_path: Path, bad: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Carry equality alone hides dropped low bits. Changes outside a pulse must also stop.
    from types import SimpleNamespace as NS
    from unittest.mock import patch

    import c2_residual_math as op
    import c2_residual_v2 as current
    import torch
    import z_c2_public_dry as dry
    from z_c2_residual_dry import Unrounded

    c = dry.c

    class Faulty(Unrounded):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> tuple:
            norm, carry = super().forward(a, b)
            if bad == "late_norm":
                norm = norm * 0
            return norm, carry

    monkeypatch.setattr(dry, "Norm", Faulty)
    monkeypatch.setattr(dry.v, "Driver", current.Driver)
    driver = dry.driver(({3}, {0}))
    split = op.split

    def fault(pair: tuple, rows: dict) -> tuple:
        x, y, n, k = split(pair, rows)
        if rows:
            i = next(iter(rows))
            if bad == "drop":
                y[i] = 0
            if bad == "wrong":
                x[i] += 1
            if bad == "neighbor" and len(x) > 1:
                x[1 - i] += 1
        return x, y, n, k

    monkeypatch.setattr(op, "split", fault)
    f = c.Fixture((6, 7), (2, 3, 2), c.EARLY, 1)
    bank = c.vectors(torch.ones(c.WIDTH))

    def run() -> None:
        with patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}), driver.installed():
            driver.batch_run([dry.live.row(f, bank, "sham"), dry.live.row(f, bank, "zero")])

    if bad == "none":
        run()
        assert driver.pulses == 1 and driver.coordinates == 2560 and driver.clipped == 0
    else:
        with pytest.raises(
            ValueError,
            match={
                "drop": "zero remainder",
                "wrong": "split target",
                "neighbor": "inactive split",
                "late_norm": "normalized branch",
            }[bad],
        ):
            run()
    assert not driver.engine.tap._forward_hooks and not driver.engine.norm._forward_hooks


def test_bad_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Counting the zero arm instead of actual arithmetic pulses would inflate apparent coverage.
    import json

    import c2_residual_audit as audit

    monkeypatch.setattr(audit, "prior", lambda _: {})
    f = tmp_path / "route.json"
    base = dict(pulses=1, coordinates=2560, preserved=2560, clipped=0)
    f.write_text(json.dumps(base))
    assert audit.reconcile(tmp_path) == dict(preserved=2560, clipped=0)
    for key in base:
        f.write_text(json.dumps(dict(base, **{key: base[key] + 1})))
        with pytest.raises(ValueError, match="remainder counts"):
            audit.reconcile(tmp_path)
