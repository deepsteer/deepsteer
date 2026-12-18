"""Prospective A96 repair. Keep both archived session entry points immutable."""

from __future__ import annotations

import time

import torch
from c2_decode_rules import SITES
from c2_decode_run import append
from c2_qual_data import require
from c2_reach_run import Session as Frozen


def memory() -> dict:
    """Observe allocator and whole-device bytes separately, without clearing the cache."""
    free, total = torch.cuda.mem_get_info(0)
    stats = torch.cuda.memory_stats(0)
    return dict(
        at=time.time(),
        allocated=stats["allocated_bytes.all.current"],
        peak_allocated=stats["allocated_bytes.all.peak"],
        reserved=stats["reserved_bytes.all.current"],
        peak_reserved=stats["reserved_bytes.all.peak"],
        inactive_split=stats["inactive_split_bytes.all.current"],
        retries=stats["num_alloc_retries"],
        ooms=stats["num_ooms"],
        device_free=free,
        device_total=total,
    )


class Session(Frozen):
    """Normalize the legacy baseline handoff before the frozen tensor stack."""

    def block(
        self,
        rows: list,
        draw: int,
        site: str | None = None,
        arm: str = "zero",
        vectors: dict | None = None,
        past: list | None = None,
    ) -> dict:
        """Require exactly the expected rows, including active singleton follow-ups."""
        ids = {c["id"] for c in rows}
        require(bool(rows) and len(ids) == len(rows), "batch roster")
        if site is None:
            require(
                arm == "zero"
                and (vectors is None or (bool(past) and vectors == dict.fromkeys(ids))),
                "unexpected baseline intervention",
            )
            vectors = None
        else:
            require(site in SITES and arm != "zero", "active site")
            require(
                isinstance(vectors, dict)
                and vectors.keys() == ids
                and all(isinstance(v, torch.Tensor) for v in vectors.values()),
                "missing active intervention tensor",
            )
            require(
                all(v.shape == self.z.shape and bool(v.isfinite().all()) for v in vectors.values()),
                "invalid active intervention tensor",
            )
        return super().block(rows, draw, site, arm, vectors, past)

    def project(
        self,
        phase: str,
        key: str | None = None,
        duration: float = 0.0,
        release: str | None = None,
    ) -> None:
        """Leave the registered clock and peak-allocated gate authoritative."""
        if not self.dry:
            append(self.out / "memory.jsonl", dict(phase=phase, calls=self.calls, **memory()))
        super().project(phase, key, duration, release)
