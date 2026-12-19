"""§19.341. Group-weighted anchored preferences and independent certification."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import c2_correct_train as fit
import c2_gdiag as gd
import c2_pair_train as tr
import torch
from c2_dpo import target_logprob
from torch.nn import functional as F

OBSERVE = (33, 34, 36, 64, 65, 96)


def terms(scores: list, refs: list, weights: tuple) -> tuple:
    """Multiply full positive and eligible contrasts by the same detached coefficient."""
    anchor = scores[0][0][0].new_zeros(())
    preference = anchor
    items = []
    if len(weights) != 2 or any(type(k) is not float or not 0 < k <= 1.05 for k in weights):
        raise ValueError("invalid weights")
    for row, ref, scale in zip(scores, refs, weights, strict=True):
        (good, n), bad, extra = row
        if n <= 0 or (extra and not bad):
            raise ValueError("invalid targets")
        nll = -good / n
        factor = 0.45 * scale
        anchor = anchor + factor * nll
        shift = good - ref[0]
        item = dict(nll=nll.item(), chosen_shift=shift.item(), coefficient=factor, comparisons=[])
        for j, weight in enumerate((0.75, 0.25) if extra else (1.0,) if bad else (), 1):
            delta = row[j][0] - ref[j]
            m = 0.1 * (shift - delta)
            penalty = F.softplus(-m)
            preference = preference + factor * weight * penalty
            sig = torch.sigmoid(-m.detach()).item()
            item["comparisons"].append(
                dict(
                    margin=m.item(),
                    weight=weight,
                    penalty=penalty.item(),
                    rejected_shift=delta.item(),
                    sigmoid=sig,
                    slope=factor * weight * sig,
                    negative="original" if j == 1 else "exit",
                )
            )
        items.append(item)
    return dict(anchor=anchor, preference=preference), items


def direct(scores: list, refs: list, weights: tuple) -> torch.Tensor:
    """Rebuild independently as a dot product of chosen NLL and binary log likelihoods."""
    losses = []
    for row, ref in zip(scores, refs, strict=True):
        chosen, count = row[0]
        value = -chosen / count
        if row[1]:

            def penalty(j: int) -> torch.Tensor:
                return -F.logsigmoid(((chosen - row[j][0]) - (ref[0] - ref[j])) / 10)

            x = penalty(1)
            value = value + ((3 * x + penalty(2)) / 4 if row[2] else x)
        losses.append(value)
    vec = torch.stack(losses)
    return 0.45 * vec.dot(vec.new_tensor(weights))


def forward(wb: Any, rows: list) -> list:
    """Compute each distinct target once per row, sharing the positive across comparisons."""
    return [[target_logprob(wb, *x) if x else None for x in row] for row in rows]


def replay_check(wb: Any, params: list, batch: tuple, rec: dict, work: Path) -> None:
    """Certify the first ordinary gradient without substituting the independent replay."""
    rows, refs, retain, weights = batch
    actual = tr.vector(params)
    isolation = {}
    with gd.passive(wb.model, params, isolation):
        term = direct(forward(wb, rows), refs, weights)
        term.backward()
        total = term.item()
        for row in retain:
            v, n = target_logprob(wb, *row)
            other = -v / n * (0.55 / len(retain))
            other.backward()
            total += other.item()
        expected = tr.vector(params)
    ratio = ((actual - expected).norm() / expected.norm()).item()
    passed = ratio < 0.02 and abs(rec["loss"] - total) <= 1e-5
    rec["checked_sha256"] = gd.digest(actual)
    if not passed:
        for key, v in (("ordinary", actual), ("direct", expected)):
            # The shared transfer excludes .pt outside adapters, including on partial runs.
            torch.save(v.cpu(), work / (key + ".tensor"))
    tr.write(
        work / "agreement.json",
        dict(
            passed=passed,
            relative_error=ratio if math.isfinite(ratio) else None,
            actual=rec["loss"],
            direct=total if math.isfinite(total) else None,
            isolation=isolation,
            ordinary_sha256=rec["checked_sha256"],
        ),
    )
    if not passed:
        raise ValueError("gradient or loss mismatch")


def observe(wb: Any, params: list, batch: tuple, rec: dict) -> None:
    """Measure separate components in an isolated replay. Never rebuild the training update."""
    rows, refs, retain, weights = batch
    g = tr.vector(params)
    isolation = {}
    with gd.passive(wb.model, params, isolation):
        components, _ = terms(forward(wb, rows), refs, weights)
        vectors = {}
        for k, v in components.items():
            if v.requires_grad:
                v.backward(retain_graph=True)
            vectors[k] = tr.vector(params)
            wb.model.zero_grad(set_to_none=True)
        del components
        for x in retain:
            v, n = target_logprob(wb, *x)
            (-0.55 * v / (n * len(retain))).backward()
        vectors["retain"] = tr.vector(params)
        residual = (sum(vectors.values()) - g).norm()
        rec["observation"] = dict(
            isolation=isolation,
            residual=residual.item(),
            relative=(residual / g.norm()).item(),
            norms={k: v.norm().item() for k, v in vectors.items()},
            dots={
                a + "." + b: (x @ y).item()
                for a, x in vectors.items()
                for b, y in vectors.items()
                if a <= b
            },
        )


def gradient(
    wb: Any, params: list, batch: tuple, step: int, work: Path, observe_steps: tuple = OBSERVE
) -> dict:
    """Ordinary joint backward, then retain accumulation and passive diagnostics."""
    rows, refs, retain, weights = batch
    components, details = terms(forward(wb, rows), refs, weights)
    sum(components.values()).backward()
    rec = dict(
        step=step,
        narrative_norm=tr.vector(params).norm().item(),
        pairs=details,
        losses={k: v.item() for k, v in components.items()},
        retain=[],
    )
    for x in retain:
        val, n = target_logprob(wb, *x)
        (-0.55 * val / (len(retain) * n)).backward()
        rec["retain"].append(-val.item() / n)
    rec["losses"]["retain"] = 0.55 * sum(rec["retain"]) / len(retain)
    rec["loss"] = sum(rec["losses"].values())
    if step == 33:
        replay_check(wb, params, batch, rec, work)
    if step in observe_steps:
        observe(wb, params, batch, rec)
    fit.clip(params, rec)
    return rec
