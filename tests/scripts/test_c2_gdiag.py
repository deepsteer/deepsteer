"""Offline §19.247 controls. No network, accelerator, private data or optimizer."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import c2_gdiag as d  # noqa: E402
import z_c2_gdiag_check as check  # noqa: E402
import z_c2_gdiag_report as report  # noqa: E402


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> tuple:
    """A linear scalar with a countable rejected path and measurable derivatives."""
    model = torch.nn.Linear(6, 1, bias=False)
    model.weight.data.fill_(-1)
    model.is_gradient_checkpointing = True
    model.device = model.weight.device
    model.gradient_checkpointing_disable = lambda: setattr(
        model, "is_gradient_checkpointing", False
    )
    model.gradient_checkpointing_enable = lambda: setattr(model, "is_gradient_checkpointing", True)
    calls = []

    def lp(wb: Any, ids: list, mask: list) -> tuple:
        calls.append((ids[0], torch.is_grad_enabled()))
        return wb.model.weight[0, ids[0]] * 1, len(mask)

    monkeypatch.setattr(d.dpo, "target_logprob", lp)
    a, b, c, e, f, g = [([i], [1] * 8) for i in range(6)]
    batch = ([(a, b), (c, e)], [[-1.0, -1.0]] * 2, [f, g])
    return (SimpleNamespace(model=model), [model.weight], batch), calls


def test_costless_control(tiny: tuple) -> None:
    # Only no-grad forwards disappear. Keep both scalar penalties and every active term.
    args, calls = tiny
    constants, actual, omit = {}, {}, {}
    v = d.capture(*args, False, "combined", constants, actual)
    assert calls == [(0, True), (1, False), (2, True), (3, False), (4, True), (5, True)]
    calls.clear()
    w = d.capture(*args, False, "factor", constants, omit)
    assert calls == [(0, True), (2, True), (4, True), (5, True)]
    assert torch.equal(v, w) and actual["details"] == omit["details"]
    assert [i for i, t in enumerate(omit["trace"]) if t["cached"]] == [1, 3]


@pytest.mark.parametrize("pref", [False, True])
def test_observer(tiny: tuple, pref: bool) -> None:
    # Reconstruction may never replace the gradient object, even on a failed replay.
    args, _ = tiny
    wb, params, batch = args
    before = d.capture(*args, pref, "combined", {}, {})
    handle = params[0].grad
    record = {}
    replay = d.capture(*args, pref, "shadow", {}, record)
    assert torch.equal(before, d.tr.vector(params)) and params[0].grad is handle
    assert record["observer"]["before"] == d.digest(before)
    assert len(record["trace"][0]["slopes"]) == 1 + int(pref)
    state = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="interrupted"), d.passive(wb.model, params, {}):
        torch.rand(1)
        raise RuntimeError("interrupted")
    assert torch.equal(state, torch.get_rng_state()) and params[0].grad is handle
    assert torch.equal(replay, d.cpu.raw(wb, params, *batch, pref, "legacy"))


def test_guard_and_ceiling() -> None:
    # At the boundary a matching loss and direction cannot rescue a scale error.
    y = torch.tensor([1.0], dtype=torch.float64)
    assert not d.contrast(y * 1.02, y, 1.0, 1.0)["within"]
    assert not d.contrast(y, y, 1.0, 1.001)["within"]
    assert d.contrast(y * 1.019, y, 1.0, 1.0)["within"]
    plan = d.schedule()
    assert len(set(plan)) == len(plan) == 32
    assert all(t == "bf16" and m in d.CORE for t, a, m in plan[:16])
    assert sum(t == "fp32" for t, a, m in plan) == 8
    assert d.allowance("combined", "fp32", 22, 1, 100, 155) == "time"
    assert d.allowance("decoder", "bf16", 22, 50, 100, 500) == "memory"


@pytest.mark.parametrize("stop", ["full", "time", "oom", "unstable", "interrupt"])
def test_bank(tiny: tuple, stop: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # An optional OOM or slow load must leave the complete essential bank verifiable.
    args, _ = tiny
    out = tmp_path / "bank"
    out.mkdir()
    d.tr.write(out / "setup.json", dict(params=[["weight", [1, 6]]]))
    monkeypatch.setattr(d, "prepare", lambda *a: args)
    capture = d.capture

    def probe(*a: Any) -> Any:
        if stop == "oom" and a[4] == "reverse":
            raise RuntimeError("fixture OOM")
        if stop == "interrupt" and a[4] == "combined":
            raise RuntimeError("early stop")
        v = capture(*a)
        return 1.1 * v if stop == "unstable" and a[4] == "direct2" else v

    monkeypatch.setattr(d, "capture", probe)
    if stop == "time":
        monkeypatch.setattr(
            d,
            "allowance",
            lambda mode, dtype, *a: "time" if mode in d.EXTRA or dtype == "fp32" else "",
        )
    if stop == "interrupt":
        with pytest.raises(RuntimeError, match="early stop"):
            d.run(out, True)
    else:
        d.run(out, True)
        status = json.loads((out / "summary.json").read_text())
        assert status["stable"] == (stop != "unstable")
    dest = tmp_path / "audit"
    report.report(out, dest)
    count = {"full": 32, "interrupt": 2}.get(stop, 16)
    assert len(json.loads((dest / "report.json").read_text())["available"]) == count
    path = out / "bf16_pref_direct.json"
    row = json.loads(path.read_text())
    row["sha256"] = "bad"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="drift"):
        d.load(path)


@pytest.mark.parametrize("price,elapsed", [(1.19, 1), (1.18, 4560), (None, 480)])
def test_guard(
    price: float | None, elapsed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No inherited long-session timeout, fallback price or stale approval.
    rate = tmp_path / "quote"
    if price:
        rate.write_text(
            json.dumps(
                dict(
                    provider="thunder",
                    gpu="a100xl",
                    cost_source="the CLI's estimate",
                    cost_per_hr=price,
                )
            )
            + "\n"
        )
    stopped = []
    child = SimpleNamespace(pid=123, poll=lambda: None, wait=lambda: 0)
    monkeypatch.setattr(check.os, "killpg", lambda pid, sig: stopped.append(pid))
    monkeypatch.setattr(check.time, "sleep", lambda s: pytest.fail("missed guard"))
    assert check.guard(child, rate, check.time.monotonic() - elapsed) == 1
    assert stopped == [123]
