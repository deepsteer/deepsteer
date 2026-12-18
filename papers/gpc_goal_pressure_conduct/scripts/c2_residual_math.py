"""A101. Keep the FP32 rounding remainder subject to the exact BF16 target."""

from __future__ import annotations

import torch
from c2_qual_data import require


def project(target: torch.Tensor, remainder: torch.Tensor) -> torch.Tensor:
    """Project a BF16-representable FP32 error onto the target's rounding interval.

    Within binade E (biased), the half-gap is 2**(E-135). On the side
    toward zero at an exact normal power of two use the preceding binade.
    BF16 subnormals have fixed spacing 2**-133. At E=1 the half-gap is
    below this spacing, so only zero fits. Work in positive BF16 bit
    patterns to handle subnormals and the virtual 2**128 neighbor exactly.
    """
    require(
        target.dtype == torch.bfloat16
        and remainder.dtype == torch.float32
        and target.shape == remainder.shape,
        "projection inputs",
    )
    mag = target.view(torch.int16).int() & 0x7FFF
    exp = mag >> 7
    inward = (target < 0) != (remainder < 0)
    lower = inward & ((mag & 127) == 0)
    e = (exp - lower.int()).clamp_min(1)
    # The normal half-gap has biased exponent E-8. Smaller powers
    # are integral multiples of the least positive subnormal for E>=2.
    sub = torch.ones_like(e) << (e - 2).clamp(0, 6)
    midpoint = torch.where(e >= 9, (e - 8) << 7, torch.where(e >= 2, sub, 0))
    # An odd target loses the tie. Its largest legal error is the
    # immediate BF16 predecessor of the midpoint (unless already zero).
    bound = (midpoint - (mag & 1)).clamp_min(0)
    radius = bound.to(torch.int16).view(torch.bfloat16).float()
    nearest = torch.minimum(remainder.abs(), radius).copysign(remainder)
    return nearest.bfloat16()


def check(original: torch.Tensor, target: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Verify preservation and nearest admissible value without computing a radius."""
    require(
        original.dtype == torch.float32
        and q.dtype == target.dtype == torch.bfloat16
        and q.shape == target.shape == original.shape,
        "readback",
    )
    t = target.float()
    v = q.float()
    require(
        torch.isfinite(t).all()
        and torch.isfinite(original).all()
        and torch.isfinite(v).all()
        and torch.equal(original.bfloat16().float(), original),
        "nonfinite or unrepresentable remainder",
    )
    require(torch.equal((t + v).bfloat16(), target), "target carry")
    clipped = v != original
    compatible = (t + original).bfloat16() == target
    require(torch.equal(clipped, ~compatible), "compatible remainder changed")
    require(
        ((v.abs() <= original.abs()) & ((v == 0) | ((v < 0) == (original < 0)))).all(),
        "wrong clipping direction",
    )
    # Increasing magnitude by one BF16 encoding is the next representable
    # value toward the original remainder, even when q is signed zero.
    successor = ((q.view(torch.int16).int() & 0x7FFF) + 1).to(torch.int16)
    neighbor = successor.view(torch.bfloat16).float().copysign(original)
    require(not (clipped & ((t + neighbor).bfloat16() == target)).any(), "not nearest")
    return clipped


def split(pair: tuple[torch.Tensor, torch.Tensor], rows: dict[int, torch.Tensor]) -> tuple:
    """Return the two BF16 summands and count delivered / clipped coordinates."""
    a, b = pair
    require(
        a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape and a.ndim == 2, "split inputs"
    )
    if not rows:
        return a, b, 0, 0
    idx = list(rows)
    dose = torch.stack(list(rows.values())).to(a.device)
    require(
        min(idx) >= 0
        and max(idx) < len(a)
        and dose.shape == (len(idx), a.size(1))
        and dose.dtype == torch.float32
        and torch.isfinite(dose).all(),
        "dose",
    )
    total = a[idx].float() + b[idx].float()
    h = total.bfloat16()
    r = total - h.float()
    target = (h.float() + dose).bfloat16()
    require(torch.equal(h, a[idx] + b[idx]), "original carry")
    x, y = a.clone(), b.clone()
    x[idx] = target
    y[idx] = project(target, r)
    # Validate the actual second summand in packed row order, including active doses.
    q = y[idx]
    clipped = check(r, target, q)
    require(not ((dose == 0) & ((target.float() + q.float()) != total)).any(), "neutral arithmetic")
    return x, y, target.numel(), int(clipped.sum().item())
