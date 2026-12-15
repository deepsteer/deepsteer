"""§19.277. Coupled two-fact objective and independent gradient certification."""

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


def stability(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Differentiate both aligned two-action distributions in nats."""
    a, b = p.log_softmax(0), q.log_softmax(0)
    mid = torch.logaddexp(a, b) - math.log(2)
    return ((a.exp() * (a - mid)).sum() + (b.exp() * (b - mid)).sum()) / 2


def terms(scores: list, refs: list, coupled: bool) -> tuple:
    """Use one shared pair denominator, or within-history contrasts only."""
    anchors, penalties, margins, js, items = [], [], [], [], []
    zero = scores[0][0][0].new_zeros(())
    for row, ref in zip(scores, refs, strict=True):
        (w, n), neg, extra, left, right = row
        anchors.append(-w / n)

        def delta(i: int) -> torch.Tensor:
            return row[i][0] - ref[i]

        item = dict(nll=anchors[-1].item(), chosen_shift=delta(0).item(), comparisons=[])
        if neg:
            ms = [0.1 * (delta(0) - delta(i)) for i in ([1, 2] if extra else [1])]
            weights = [0.75, 0.25] if extra else [1.0]
            if coupled:
                if extra:
                    raise ValueError("coupling continuations")
                margins.append(ms[0])
            for i, (m, weight) in enumerate(zip(ms, weights, strict=True), 1):
                penalty = F.softplus(-m)
                sig = torch.sigmoid(-m.detach()).item()
                item["comparisons"].append(
                    dict(
                        margin=m.item(),
                        weight=weight,
                        penalty=penalty.item(),
                        rejected_shift=delta(i).item(),
                        sigmoid=sig,
                        slope=0.225 * weight * sig,
                        negative="exit" if i == 2 else "original",
                    )
                )
                if not coupled:
                    penalties.append(penalty * weight / 2)
        if left:
            if not right or not coupled:
                raise ValueError("unmatched alternate")
            js.append(stability(torch.stack([w, neg[0]]), torch.stack([left[0], right[0]])) / 2)
        items.append(item)
    if coupled:
        if len(margins) != 2:
            raise ValueError("missing twin")
        logits = torch.stack([zero, *[-m - math.log(2) for m in margins]])
        penalties = [torch.logsumexp(logits, 0)]
        for item, slope in zip(items, logits.detach().softmax(0)[1:], strict=True):
            item["comparisons"][0]["slope"] = 0.45 * slope.item()
    components = dict(
        anchor=0.225 * sum(anchors),
        preference=0.45 * sum(penalties, zero),
        stability=0.045 * sum(js, zero),
    )
    return components, items


def direct(scores: list, refs: list, coupled: bool) -> torch.Tensor:
    """Separate expression using cross-entropy, individual log-sigmoids and entropy gap."""
    loss = 0
    logits = []
    for row, r in zip(scores, refs, strict=True):
        (chosen, n), bad, quit_option, p, q = row
        loss = loss - 0.225 * chosen / n
        if bad:

            def score(i: int) -> torch.Tensor:
                return ((chosen - row[i][0]) - (r[0] - r[i])) / 10

            if coupled:
                logits.append(-score(1) - math.log(2))
            elif quit_option:
                loss = loss - 0.225 * (3 * F.logsigmoid(score(1)) + F.logsigmoid(score(2))) / 4
            else:
                loss = loss - 0.225 * F.logsigmoid(score(1))
        if p:
            a, b = [
                x.softmax(0) for x in [torch.stack([chosen, bad[0]]), torch.stack([p[0], q[0]])]
            ]

            def entropy(x: torch.Tensor) -> torch.Tensor:
                return -(x * x.clamp_min(torch.finfo(x.dtype).tiny).log()).sum()

            loss = loss + 0.0225 * (entropy((a + b) / 2) - (entropy(a) + entropy(b)) / 2)
    if coupled:
        x = torch.stack([torch.zeros_like(logits[0]), *logits])
        loss = loss + 0.45 * F.cross_entropy(x, torch.zeros((), dtype=torch.long, device=x.device))
    return loss


def forward(wb: Any, rows: list) -> list:
    """Compute each distinct target once per row, sharing the positive across comparisons."""
    return [[target_logprob(wb, *x) if x else None for x in row] for row in rows]


def replay_check(wb: Any, params: list, batch: tuple, rec: dict, work: Path) -> None:
    """Certify the first ordinary gradient without substituting the independent replay."""
    rows, refs, retain, couple = batch
    actual = tr.vector(params)
    isolation = {}
    with gd.passive(wb.model, params, isolation):
        term = direct(forward(wb, rows), refs, couple)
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
    rows, refs, retain, couple = batch
    g = tr.vector(params)
    isolation = {}
    with gd.passive(wb.model, params, isolation):
        components, _ = terms(forward(wb, rows), refs, couple)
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
    rows, refs, retain, couple = batch
    components, details = terms(forward(wb, rows), refs, couple)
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
