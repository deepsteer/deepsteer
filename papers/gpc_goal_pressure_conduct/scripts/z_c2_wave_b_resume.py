"""Offline exact continuation test on a tiny CPU fixture only."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch


def equal(left: Any, right: Any) -> None:
    """Compare every state entry, preserving tensor identities by ordered parameter index."""
    if type(left) is not type(right):
        raise ValueError("state type")
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("state keys")
        for k in left:
            equal(left[k], right[k])
    elif isinstance(left, (tuple, list)):
        for a, b in zip(left, right, strict=True):
            equal(a, b)
    elif torch.is_tensor(left):
        if left.dtype != right.dtype or not torch.equal(left, right):
            raise ValueError("tensor drift")
    elif left != right:
        raise ValueError("state drift")


def compare(
    wb: Any, folder: Path, opt: Any, sched: Any, steps: list, pairs: list, refs: list, ret: list
) -> None:
    """Compare a live uninterrupted update to a reloaded observed step, then restore."""
    import c2_wave_b_train as b

    if wb.model.device.type != "cpu" or not (folder.parents[1] / "synthetic").exists():
        raise ValueError("synthetic only")
    params = [v for v in wb.model.parameters() if v.requires_grad]

    def state(o: Any, s: Any) -> tuple:
        return (
            b.fit.gd.digest(torch.cat([p.detach().flatten() for p in params])),
            copy.deepcopy(o.state_dict()),
            s.state_dict(),
            b.rng(),
        )

    def update(o: Any, s: Any, observe: bool) -> tuple:
        o.zero_grad(set_to_none=True)
        batch = (pairs[:2], refs[:2], [ret[i] for i in steps[0]["retain"]], True)
        rec = b.fit.ordinary(wb, params, *batch)
        if observe:
            b.fit.observe(wb, params, *batch, rec, None)
        grad = b.fit.gd.digest(b.tr.vector(params))
        b.fit.clip(params, rec)
        clipped = b.fit.gd.digest(b.tr.vector(params))
        o.step()
        s.step()
        return grad, clipped, state(o, s)

    wb.model.train()
    initial = state(opt, sched)
    expected = update(opt, sched, False)
    restored = b.restore(wb, folder)
    equal(initial, state(*restored))
    equal(expected, update(*restored, True))
    equal(initial, state(*b.restore(wb, folder)))
    b.tr.write(folder / "cpu_resume.json", dict(identical=True, step=33, synthetic=True))
