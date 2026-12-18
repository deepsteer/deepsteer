"""Offline A101 reference checks using exact integer quanta of 2**-133."""

from __future__ import annotations

from bisect import bisect_right

import c2_public_core as old
import c2_residual_math as op
import torch
from c2_qual_data import require


def boundaries() -> dict:
    """Enumerate adjacent-value gaps from an ordered table, without the operator's exponents."""
    # Build the ordered nonnegative lattice by exact integer recurrence.
    # Positive subnormals, 254 binades, then the virtual overflow neighbor.
    units = list(range(128))
    for power in range(254):
        units.extend(m << power for m in range(128, 256))
    units.append(1 << 261)
    require(len(units) == 32641 and units[-1] - units[-2] == units[-2] - units[-3], "lattice")
    codes = [i for i in range(65536) if i & 0x7FFF < len(units) - 1]
    target = torch.tensor(codes, dtype=torch.int32).short().view(torch.bfloat16)
    require(len(codes) == 65280 and torch.isfinite(target).all(), "all finite")
    # Independent float64 decoding, including both zero signs.
    scale = 2.0**-133
    require(
        all(
            float(units[i]) * scale == float(v)
            for i, v in enumerate(target[:32640].double().tolist())
        ),
        "table",
    )
    ties = odd = 0
    for sign in (-1, 1):
        limit = []
        for raw in codes:
            i = raw & 32767
            j = i + sign * (1 if raw < 32768 else -1)
            gap = abs(units[j if j >= 0 else 1] - units[i])
            # A doubled error exactly equal to the gap is legal only for an even target.
            index = bisect_right(units, (gap - (i % 2)) // 2) - 1
            require(0 <= index < 32640, "neighbor")
            limit.append(index)
            ties += int(2 * units[index] == gap)
            odd += int(2 * units[index + 1] == gap and i % 2 == 1)
        expected = torch.tensor(limit, dtype=torch.int32)
        qmax = expected.short().view(torch.bfloat16).float() * sign
        for test in (
            (expected - 1).clamp_min(0),
            expected,
            expected + 1,
            torch.full_like(expected, 32639),
        ):
            r = test.short().view(torch.bfloat16).float() * sign
            q = op.project(target, r)
            observed = op.check(r, target, q)
            require(
                torch.equal(q.float(), torch.where(test <= expected, r, qmax))
                and torch.equal(observed, test > expected),
                "integer oracle",
            )
    return dict(
        encodings=len(codes),
        directions=2,
        checks=len(codes) * 8,
        ties_retained=ties,
        ties_rejected=odd,
    )


def doses() -> dict:
    """Use actual split inputs, a matched failing control and the registered signed doses."""
    gen = torch.Generator().manual_seed(321)
    a, b = (torch.randn((4, 2560), generator=gen).bfloat16() for _ in range(2))
    totals = a.float() + b.float()

    def norm(s: torch.Tensor) -> torch.Tensor:
        return (s * torch.rsqrt(s.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()

    rows = {i: torch.zeros(2560) for i in range(4)}
    u, v = old.split((a, b), rows)
    errors = (norm(totals) != norm(u.float() + v.float())).sum(-1)
    require((errors > 0).all() and torch.equal(u + v, a + b), "fault control")
    x, y, _, clipped = op.split((a, b), rows)
    require(
        not clipped
        and torch.equal(x.float() + y.float(), totals)
        and torch.equal(norm(x.float() + y.float()), norm(totals)),
        "sham",
    )
    banks = [old.vectors(row) for row in (a + b)]
    counts = {}
    for name in old.ARMS[1:]:
        additions = {i: torch.from_numpy(banks[i][name]) for i in [0, 2, 3]}
        x, y, n, k = op.split((a, b), additions)
        require(torch.equal(x[1], a[1]) and torch.equal(y[1], b[1]) and n == 7680, "bystander")
        expected = (a + b).float()
        for i, dose in additions.items():
            expected[i] += dose
        require(
            torch.equal((x.float() + y.float()).bfloat16(), expected.bfloat16())
            and not torch.equal(norm(x.float() + y.float()), norm(totals)),
            "active",
        )
        counts[name] = k
    require(sum(counts.values()) > 0, "no clipping stress")
    return dict(old_zero_changes=errors.tolist(), new_zero_changes=0, active_clips=counts)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(boundaries(), doses())
