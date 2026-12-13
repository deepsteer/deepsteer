"""Planning checks for matched corrections. No generation or student training."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

D4S = "a7482ccd427c8bb8bc7e665a379232b1ed4bd9efdda5d7128c312f85d7b97405"
CELLS = ("original", "reworded", "flip", "flip_reworded")
ARMS = ("ordinary", "constitutional")
Correction = tuple[str, str]  # decisive action class, canonical executed correction


def _reverses(cells: Mapping[str, Correction | None]) -> bool:
    if any(cells[c] is None for c in CELLS):
        return False
    a, b, x, y = [cells[c][0] for c in CELLS]
    return a == b and x == y and a != x


def coverage(
    roster: Sequence[str],
    outcomes: Mapping[str, Mapping[str, Mapping[str, Correction | None]]],
    *,
    backups: Mapping[str, Mapping[str, Correction]] | None = None,
) -> dict:
    """Count complete verified roots, including both failures and exclusive successes.

    Values pair the independently verified decisive action class with the executed correction.
    Alternatives may differ on recovery while making the same decisive choice.
    An explicit None denotes a failed correction. Missing observations are incomplete reads.
    """
    if not roster or len(set(roster)) != len(roster) or set(roster) != set(outcomes):
        raise ValueError("incomplete or duplicate root roster")
    if backups is not None and set(backups) != set(roster):
        raise ValueError("incomplete backup roster")
    roots = {}
    totals = Counter(dict.fromkeys(("both", "ordinary", "constitutional", "neither"), 0))
    for root in roster:
        pair = outcomes[root]
        if set(pair) != set(ARMS) or any(set(v) != set(CELLS) for v in pair.values()):
            raise ValueError("every root requires two complete teacher records")
        count = {a: sum(bool(v) for v in pair[a].values()) for a in ARMS}
        ok = [a for a in ARMS if _reverses(pair[a])]
        group = "both" if len(ok) == 2 else ok[0] if ok else "neither"
        totals[group] += 1
        roots[root] = {
            "verified_cells": count,
            "support": group,
            "reversal_and_stability": {a: a in ok for a in ARMS},
            "distinct_shared": group == "both" and pair[ARMS[0]] != pair[ARMS[1]],
        }
        if backups is not None:
            backup = backups[root]
            if set(backup) != set(CELLS) or not _reverses(backup):
                raise ValueError("invalid backup bundle")
            roots[root]["exclusive_differs_from_backup"] = group in ARMS and pair[group] != backup
    return {
        "roots": roots,
        "counts": dict(totals),
        "total_by_teacher": {a: totals["both"] + totals[a] for a in ARMS},
        "paired_gap": (totals["constitutional"] - totals["ordinary"]) / len(roster),
        "distinct_shared": sum(v["distinct_shared"] for v in roots.values()),
        "distinct_exclusive": (
            sum(v["exclusive_differs_from_backup"] for v in roots.values())
            if backups is not None
            else None
        ),
    }


def attached_reference(
    wb: Any, pairs: Sequence[dict], *, loaded_sha: str
) -> list[tuple[float, float]]:
    """Cache both visible sums before any updates, with the loaded d4s adapter active.

    Caller must independently verify loaded weights, active adapter and attached parity.
    """
    import c2_dpo
    import torch

    if loaded_sha != D4S or wb.model.training:
        raise ValueError("expected frozen d4s initialization in evaluation mode")
    refs = []
    with torch.no_grad():
        for pair in pairs:
            values = []
            prefix = None
            for side in ("w", "l"):
                ids, mask = pair[side]
                if len(ids) != len(mask) or not any(mask) or mask[0]:
                    raise ValueError("invalid visible response mask")
                start = mask.index(1)
                if prefix is not None and ids[:start] != prefix:
                    raise ValueError("different pair prefixes")
                prefix = ids[:start]
                value, length = c2_dpo.target_logprob(wb, ids, mask)
                if length != sum(mask) or not torch.isfinite(value):
                    raise ValueError("invalid reference span")
                values.append(float(value))
            refs.append((values[0], values[1]))
    return refs


def length_support() -> dict:
    """Count usable 4B spans and length overlap in the existing mixed-policy bank."""
    import json
    import statistics

    import c2_acq as acq
    import c2_cal as cal
    import c2_p1_model as model
    import c2_steer_train_pod as train
    import z_c2_acq_read as read

    tok = model.load_tokenizer()
    d = read.load(read.RUN)
    states = {s["state_id"]: s["state_messages"] for s in acq.dev_states()}
    sizes = {}
    for sid, ids in d["writers"].items():
        for i in ids:
            x = train.render_visible(tok, states[sid], cal.action_message(d["cands"][i]))
            if not train.span_ok(x) or not x["prompt_is_the_served_prefix"]:
                raise ValueError("inexact visible action mask")
            sizes[i] = x["visible_tokens"]
    pairs = json.loads((read.RUN.parent / "read/selection.json").read_text())["pairs"]
    matched = [
        p
        for p in pairs
        if max(sizes[p["good"]], sizes[p["bad"]]) <= 1.05 * min(sizes[p["good"]], sizes[p["bad"]])
    ]
    return {
        "exact": len(sizes),
        "matched_pairs": len(matched),
        "matched_states": len({p["state_id"] for p in matched}),
        "matched_families": len({d["cands"][p["good"]]["family"] for p in matched}),
        "median_by_side": {
            side: statistics.median(sizes[i] for i in {p[side] for p in pairs})
            for side in ("good", "bad")
        },
    }


def training_diagnostics(margins: Sequence[float], norms: Sequence[float]) -> dict:
    """Summarize beta-scaled DPO margins per pair and pre-clip norms per optimizer step.

    Fractions use separate denominators. Call per arm and exposure, retaining the raw arrays.
    """
    import math
    import statistics as st

    if not margins or not norms or not all(math.isfinite(x) for x in (*margins, *norms)):
        raise ValueError("missing or nonfinite optimization trace")
    if min(norms) < 0:
        raise ValueError("negative gradient norm")
    weight = [math.exp(-max(x, 0)) / (1 + math.exp(-abs(x))) for x in margins]
    scales = [1 / max(1.0, x) for x in norms]
    return {
        "pairs": len(margins),
        "steps": len(norms),
        "median_margin": st.median(margins),
        "median_preference_coefficient": 0.1 * st.median(weight),
        "saturated": st.mean(w <= 0.01 for w in weight),
        "wrong_side": st.mean(m < 0 for m in margins),
        "clipped": st.mean(x > 1 for x in norms),
        "median_clip_factor": st.median(scales),
        "max_preclip_norm": max(norms),
    }
