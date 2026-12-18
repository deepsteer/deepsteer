"""§19.326. Offline public callbacks, FP32 normalization and process handoffs."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import c2_residual_audit as audit
import c2_residual_pod as pod
import c2_residual_v2 as current
import torch
import z_c2_public_dry as public
import z_c2_release_dry as release
import z_c2_residual_verify as verify


class Unrounded(public.Norm):
    """Test the fallback's two outputs from the same sum, before carry rounding."""

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> tuple:
        x = a.float() + b.float()
        norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return (norm * (self.weight.float() + 1)).bfloat16(), x.bfloat16()


def main() -> None:
    """Use the actual successor callbacks throughout the historical fixture roster."""
    torch.set_num_threads(1)
    print("Integer lattice", verify.boundaries())
    print("Matched old and new control", verify.doses())
    out = Path(sys.argv[-1])
    masks = public.c.dm.masks

    def vocab(tok: Any) -> tuple:
        return masks(tok) if tok is not None else ({3}, {0})

    with (
        patch.object(public, "Norm", Unrounded),
        patch.object(public.c.dm, "masks", vocab),
        patch.object(public.v, "Driver", current.Driver),
        patch.object(public.live, "run", current.run),
    ):
        public.main()
    print("Remainder accounting", audit.reconcile(out / "fixture", 64))
    with patch.object(release, "pod", pod):
        release.exercise(out / "processes")


if __name__ == "__main__":
    main()
