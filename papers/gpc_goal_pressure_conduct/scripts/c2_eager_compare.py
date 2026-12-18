"""Paired forced probe checks for public inputs. No trajectory recording."""

from __future__ import annotations

from typing import Any

import torch
from c2_decode_model import pulse
from c2_qual_data import require

FIELDS = ("sum", "carry", "norm", "logits")


@torch.no_grad()
def native_step(
    m: Any, ids: torch.Tensor, mask: torch.Tensor, cache: Any, doses: torch.Tensor
) -> tuple[dict, Any]:
    """Read the next HF block after the unmodified native cached pulse."""
    result = {}

    def observe(module: Any, args: tuple, output: torch.Tensor) -> None:
        require(not result, "duplicate norm")
        result["sum"] = args[0][:, 0].detach().clone()
        result["carry"] = result["sum"]
        result["norm"] = output[:, 0].detach().clone()

    require(ids.shape == (len(doses), 1) and cache is not None, "one consumed token")
    hook = m.get_base_model().model.layers[16].input_layernorm.register_forward_hook(observe)
    try:
        out = pulse(m, ids, mask, cache, doses)
        require(bool(result), "native hook missed")
        result["logits"] = out.logits[:, -1].detach().clone()
        return result, out.past_key_values
    finally:
        hook.remove()


def relative(x: torch.Tensor, y: torch.Tensor) -> float:
    """Reject missing reference signals and dimension changes."""
    require(
        x.ndim == 1
        and x.shape == y.shape
        and x.numel() > 0
        and torch.isfinite(x).all().item()
        and torch.isfinite(y).all().item(),
        "nonfinite or shape",
    )
    length = x.double().norm().item()
    require(length > 1e-10, "unresolved reference")
    return (x.double() - y.double()).norm().item() / length


def compare(
    hf_zero: dict,
    hf_active: dict,
    eager_zero: dict,
    eager_active: dict,
    tokens: tuple[int, int],
    active: bool,
) -> dict:
    """Check one aligned probe row, constraining the pulse even on large shared logits."""
    report = {}
    for key in FIELDS:
        a, b, c, e = [
            s[key].detach().float().cpu() for s in (hf_zero, hf_active, eager_zero, eager_active)
        ]
        limit = 0.05 if key == "logits" else 0.02
        error = max(relative(a, c), relative(b, e))
        require(error <= limit, "absolute mismatch")
        report[key] = {"relative": error}
        if not active:
            require(torch.equal(a, b) and torch.equal(c, e), "bystander drift")
            continue
        ref = b - a
        actual = e - c
        diff = relative(ref, actual)
        require(diff <= 0.05, "intervention delta")
        report[key].update(
            delta=diff,
            ratio=(actual.double().norm() / ref.double().norm()).item(),
            cosine=torch.cosine_similarity(ref.double(), actual.double(), dim=0, eps=1e-12).item(),
        )
        if key == "logits":
            i, j = tokens
            require(0 <= i < len(a) and 0 <= j < len(a) and i != j, "token contrast")
            margins = [v[i] - v[j] for v in (ref, actual)]
            gap = relative(margins[0].view(1), margins[1].view(1))
            require(gap <= 0.05, "log odds delta")
            report[key]["log_odds_delta"] = gap
    return report
