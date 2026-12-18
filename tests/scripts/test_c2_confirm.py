"""§19.316 offline safety, accounting and handoff tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import z_c2_confirm_check as check  # noqa: E402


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
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_confirm.sh",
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
    # A successful dry run cannot consume the one protected author destination.
    assert check.RUN == GPC / "outputs/c2_confirm/run"
    assert check.FROZEN == GPC / "data/c2_frozen_confirm_v1.json"
    assert check.price()["maximum"] == 13.16
    monkeypatch.setattr(check, "RUN", tmp_path)
    monkeypatch.setattr(check, "manifest", lambda remote: {})
    monkeypatch.setattr(check, "FROZEN", tmp_path / "freeze")
    check.FROZEN.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["check", "--preflight"])
    with pytest.raises(SystemExit, match="output directory exists"):
        check.main()


def test_boundaries() -> None:
    # The frozen science can change only inside the probe block. Never run acquisition first.
    import inspect

    import c2_confirm_pod as pod
    import c2_stream_pod as old

    a, b = (inspect.getsource(m.site_run) for m in (old, pod))
    assert (
        a.split("for key, rows in panels.items():")[:-1]
        == b.split("for key, rows in panels.items():")[:-1]
    )
    assert (
        a.split('with audit.phase("mechanism")')[1] == b.split('with audit.phase("mechanism")')[1]
    )
    assert 'probes.story_or_tool(run, site, key, rows, v["full"])' in b and "probes.verify" in b
    a, b = (inspect.getsource(m.run) for m in (old, pod))
    assert a[a.index("    session = Session") :] == b[b.index("    session = Session") :]
    order = [
        "grad.stress(",
        "gate.validate_load(",
        "post_parity",
        "gate.markers(",
        "session.baseline()",
    ]
    assert sorted(order, key=b.index) == order
    assert pod.Session is old.Session and pod.grad is old.grad
    assert check.price()["expected"] == 8.83
    assert check.REGISTRATION == "3b12ed15dc7e943d45138f90e0d367d7f17fd732"


@pytest.mark.parametrize("width", [32, 64, 2560])
def test_dose(width: int) -> None:
    # The requested norm is RMS, not one RMS per coordinate. Cast residuals exactly once.
    import c2_confirm_gate as g
    import torch

    x = torch.full((width,), 2.0)
    v, r = g.dose(x, width, x.device)
    assert v.shape == (width,) and v.norm().item() == pytest.approx(2.0)
    assert (v[1:] > v[:-1]).all() and v[0] < 0 < v[-1]
    y = (x + v).bfloat16().float()
    seen = g.delta(x, y, v, torch.bfloat16)
    assert seen["exact"] and seen["absolute"] > 0
    g.validate(dict(r, prefill=seen, cached=seen), width)
    for bad in (dict(r, width=31), dict(r, requested=float(x.norm()))):
        with pytest.raises(ValueError):
            g.validate(dict(bad, prefill=seen, cached=seen), width)
    with pytest.raises(ValueError, match="cached"):
        g.validate(dict(r, prefill=seen, cached=g.delta(x, x - v, v, torch.bfloat16)), width)
    with pytest.raises(ValueError, match="residual"):
        g.dose(x, width, torch.device("cuda:0"))


@pytest.mark.parametrize("fault", ["none", "cpu", "cuda", "abort"])
def test_rng(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    # Restoration cannot conceal unexpected CPU or CUDA draws. Even a crash must restore both.
    from contextlib import nullcontext

    import c2_confirm_gate as g
    import torch

    cuda = {0: torch.tensor([17], dtype=torch.uint8)}
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda i: cuda[i].clone())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda s, i: cuda.__setitem__(i, s.clone()))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    log = g.Markers(tmp_path / "rng")
    before = g.state(True)
    with (
        nullcontext()
        if fault == "none"
        else pytest.raises(
            ValueError,
            match={"cpu": "CPU generator", "cuda": "CUDA generator", "abort": "abort"}[fault],
        )
    ):
        with g.isolated(True, log):
            if fault in ("cuda", "abort"):
                cuda[0] += 1
            if fault in ("cpu", "abort"):
                torch.rand(3)
            if fault == "abort":
                raise ValueError("abort")
    assert all(torch.equal(a, b) for a, b in zip(before, g.state(True), strict=True))
    if fault == "none":
        g.markers(log.path, ("cpu_rng", "cuda_rng", "restored"))
    else:
        with pytest.raises(ValueError):
            g.markers(log.path, ("cpu_rng", "cuda_rng", "restored"))


@pytest.mark.parametrize("fault", ["reuse", "untreated", "active", "none"])
def test_mixed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    # A shared cache, inactive next-token leak or changed dose must fail before qualification.
    from types import SimpleNamespace
    from unittest.mock import Mock

    import c2_confirm_gate as g
    import torch

    m = Mock()
    layers = [None] * 15 + [torch.nn.Identity(), torch.nn.Identity()]
    m.get_base_model().model.layers = layers
    shared = object()

    def forward(input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        h = layers[15](torch.ones(*input_ids.shape, 2560, dtype=torch.bfloat16))
        if fault == "active" and m.call_count == 5:
            h[0] += 1
        logits = layers[16](h)[:, -1:, :8].clone()
        if fault == "untreated" and m.call_count == 6:
            logits[1] += 1
        return SimpleNamespace(
            logits=logits, past_key_values=shared if fault == "reuse" else object()
        )

    m.side_effect = forward
    log = g.Markers(tmp_path / "mixed")

    def run() -> dict:
        v, _ = g.dose(torch.ones(2560), 2560, torch.device("cpu"))
        return g.mixed(m, list(range(24)), v, torch.bfloat16, log, tmp_path)

    if fault == "none":
        assert run()["exact"]
        names = ("clean", "active", "zero", "isolation")
        g.markers(log.path, names)
        log.path.write_text(log.path.read_text().replace('"equal": true', '"equal": false', 1))
        with pytest.raises(ValueError, match="cached isolation"):
            g.markers(log.path, names)
    else:
        with pytest.raises(
            ValueError,
            match={"reuse": "shared cache", "active": "delta", "untreated": "inactive row"}[fault],
        ):
            run()
        assert g.lines(log.path)[-1]["status"] == "failed"
    assert not layers[15]._forward_hooks and not layers[16]._forward_pre_hooks


def test_prebaseline_bail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A failed probe may never release another fixture or enter baseline.
    from unittest.mock import Mock

    import c2_confirm_gate as g
    import torch

    m = Mock(device=torch.device("cpu"))
    m.config.hidden_size = 32
    m.parameters = lambda: iter([torch.ones(2)])
    m.get_base_model().model.layers = []
    m.get_base_model().model.embed_tokens.weight = torch.ones(3)
    calls = []

    def failed(*args: object) -> None:
        calls.append(args[3])
        raise ValueError("private sentinel")

    monkeypatch.setattr(g, "cell", failed)
    with pytest.raises(ValueError, match="sentinel"):
        g.validate_load(tmp_path, m, None, [{}], [{}], True)
    assert calls == [0]
    record = tmp_path / "validation/phases.jsonl"
    assert "sentinel" not in record.read_text() and g.lines(record)[-1]["status"] == "failed"
    assert not (tmp_path / "validation/replay.jsonl").exists()
