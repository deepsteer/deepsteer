"""Offline checks for GPC-A70. No real model, private data, fit or sampling."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import c2_dpo as dpo  # noqa: E402
import z_c2_pair_grad as audit  # noqa: E402


def test_module_metrics() -> None:
    # Scale error must be visible even with perfect cosine; one module cannot hide another.
    a, b = torch.tensor([2.0, 0.0, -1.0]), torch.tensor([1.0, 0.0, 1.0])
    names = [(s, torch.zeros(1)) for s in ["x.lora_A.a", "x.lora_B.b", "y.lora_B.b"]]
    r = audit.compare(a, b, names)
    assert r["modules"]["x"]["cosine"] == 1
    assert r["modules"]["x"]["ratio"] == 2
    assert r["modules"]["y"]["cosine"] == -1
    assert r["total"]["l2"] == pytest.approx((5 / 2) ** 0.5)
    assert audit.measure(a, torch.zeros_like(a))["l2"] is None
    with pytest.raises(ValueError, match="invalid"):
        audit.measure(a * float("nan"), b)
    with pytest.raises(ValueError, match="order"):
        audit.compare(a, b, names[:2])


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Use linear scalar log-probability stand-ins to expose exact derivatives."""
    model = torch.nn.Linear(6, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(-1.0)
    wb = SimpleNamespace(model=model)

    def lp(wb: Any, i: int, n: int) -> tuple:
        return wb.model.weight[0, i], n

    monkeypatch.setattr(dpo, "target_logprob", lp)
    return (
        wb,
        list(model.parameters()),
        [((0, 8), (1, 8)), ((2, 8), (3, 8))],
        [[-1.0, -1.0]] * 2,
        [(4, 316), (5, 364)],
    )


@pytest.mark.parametrize("pref", [False, True])
def test_components_and_observer(tiny: tuple, pref: bool) -> None:
    # The observer must not feed its reconstruction into the update, even when it disagrees.
    args = (*tiny, pref)
    a, b = (-0.039375, 0.01125) if pref else (-0.028125, 0.0)
    expected = torch.tensor([a, b, a, b, -0.275 / 316, -0.275 / 364])
    for mode in ("legacy", "split", "reverse", "direct", "combined"):
        torch.testing.assert_close(audit.raw(*args, mode), expected, rtol=1e-6, atol=1e-10)
    param = tiny[1][0]
    grad = param.grad
    grad.mul_(100)
    before = grad.clone()
    shadow, dots = audit.observe(*args)
    assert param.grad is grad and torch.equal(grad, before)
    assert not torch.equal(grad.flatten(), shadow)
    assert (dots["preference.preference"] > 0) == pref
    assert grad.norm() > 1
    # Clipping gets the original, unmodified update.
    torch.nn.utils.clip_grad_norm_(tiny[1], 1.0)
    torch.testing.assert_close(param.grad, before / (before.norm() + 1e-6))


def test_observer_failure(tiny: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    # Failure must propagate and restore gradient handles, including None, and RNG state.
    wb, params, *args = tiny
    params[0].grad = None
    state = torch.get_rng_state()

    def abort(*args: Any) -> None:
        params[0].grad = torch.randn_like(params[0])
        raise RuntimeError("observer failed")

    monkeypatch.setattr(audit.tr, "gradients", abort)
    with pytest.raises(RuntimeError, match="observer failed"):
        audit.observe(wb, params, *args, True)
    assert params[0].grad is None and torch.equal(state, torch.get_rng_state())


def test_gradient_bar_stays_strict(tiny: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    # Scalar agreement alone cannot accept a wrong gradient.
    real = audit.tr.gradients

    def drift(*args: Any) -> tuple:
        result = real(*args)
        tiny[1][0].grad.mul_(1.022)
        return result

    assert audit.tr.check_gradient(*tiny, True)["relative_error"] < 0.02
    monkeypatch.setattr(audit.tr, "gradients", drift)
    with pytest.raises(ValueError, match="gradient or loss drift"):
        audit.tr.check_gradient(*tiny, True)
