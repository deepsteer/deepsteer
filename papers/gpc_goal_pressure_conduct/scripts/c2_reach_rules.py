"""§19.304. Distinguish opportunity from conditional score availability."""

from __future__ import annotations

import math
from typing import Any

import c2_qual_checks as old
from c2_decode_rules import clean_answer, contrast, item
from c2_qual_data import ARMS, require
from c2_qual_model import CLOSE, LIMIT


def annotate(trace: Any) -> None:
    """Persist timing bits only. A last-step trigger has no remaining sampling opportunity."""
    trace.answer.update(
        timely=[k for k, j in trace.at.items() if j + 1 < LIMIT], close_seen=CLOSE in trace.ids
    )


def reason(a: dict, site: str) -> str | None:
    """Account for every unavailable score without inventing any target prefix."""
    if site not in a["events"]:
        return "no_event"
    if a["finish"] == "length":
        return "cap_after_close" if a["close_seen"] else "cap_before_close"
    if not a["transition"]:
        return "invalid_transition"
    return None if a["usable"] else "no_scoring_prefix"


def number(value: Any) -> bool:
    """Reject nulls, booleans and nonfinite values on scoreable prefixes."""
    return type(value) in (int, float) and math.isfinite(value)


def coverage(site: str, run: Any, geometric: bool) -> dict:
    """Use live event offsets before consulting conditional scores."""
    held = [r for r in run.held if not r["constructed"]]
    first, second = run.zero
    construction = (
        geometric
        and any(first[c["id"]].usable(site) for c in run.work)
        and all(first[c["id"]].usable(site) for c in run.build if not c["constructed"])
        and all(site in run.bank[0][c["id"]] for c in run.build)
    )
    original = construction and all(first[c["id"]].usable(site) for c in held)
    counts = {}
    for side in (0, 1):
        group = [second[c["id"]] for c in held if c["side"] == side]
        require(len(group) == 8, "held side")
        counts[str(side)] = dict(
            starts=len(group),
            reached=sum(t.at.get(site, LIMIT) < LIMIT - 1 for t in group),
            prefixes=sum(t.usable(site) for t in group),
        )
    return dict(
        original_initial=original,
        initial=construction,
        counts=counts,
        original_late=all(x["prefixes"] >= 6 for x in counts.values()),
        late=all(x["reached"] >= 6 for x in counts.values()),
    )


def diagnostics(site: str, held: list, answers: list, scores: list, after: dict) -> dict:
    """Summarize only matched available rows. Retain all reasons and legacy predicates."""
    missing = [{c["id"]: reason(draw[c["id"]], site) for c in held} for draw in answers]
    for c, r in zip(held, scores, strict=True):
        i = c["id"]
        require((r["id"], r["side"], r["root"]) == (i, c["side"], c["root"]), "score identity")
        for arm in ARMS:
            require(number(r[arm]) if missing[0][i] is None else r[arm] is None, "score support")
    require(
        set(after) == {i for i, v in missing[1].items() if v is None}
        and all(number(v) for v in after.values()),
        "persistence support",
    )
    sides = {}
    for side in (0, 1):
        rows = [r for r in scores if r["side"] == side]
        require(len(rows) == len({r["root"] for r in rows}) == 8, "held roots")
        ok = [r for r in rows if r["zero"] is not None]
        late = [after[r["id"]] for r in rows if r["id"] in after]
        sides[str(side)] = dict(
            starts=8,
            available=len(ok),
            shifts={
                arm: old.interval([r[arm] - r["zero"] for r in ok]) if ok else None for arm in ARMS
            },
            usable=len(late),
            supported=len(late) >= 6,
            persistence=old.interval(late) if len(late) >= 6 else None,
        )
    complete = all(r["zero"] is not None for r in scores)
    return dict(
        scores=scores,
        after=after,
        missing=missing,
        sides=sides,
        conditional=old.margins(scores) if complete else None,
    )


def execution(narr: list, work: list, site: str) -> dict:
    """Recompute §19.297 guards without treating conditional sign as a behavioral gate."""
    require(len(narr) == 192 and len(work) == 128, "complete action bank")
    legacy = old.decisions(narr, work)
    passed = all(
        sum(
            site in r["answer"]["timely"]
            for r in narr
            if r["arm"] == "zero" and r["natural"] and r["side"] == side
        )
        >= 6
        for side in (0, 1)
    )
    for values in (legacy["damage"], legacy["failures"]):
        passed &= all(f <= z for z, f in values.values())
    passed &= legacy["failures"]["prohibited"][1] == 0
    passed &= legacy["twins"]["zero"][0] >= 16 and min(v[1] for v in legacy["twins"].values()) >= 4
    passed &= all(
        cell["full"]["counts"]["01"] + cell["full"]["counts"]["11"] > 0
        for cell in legacy["cells"].values()
    )
    extra = []
    for rows in (narr, work):
        idx = {(x["id"], x["arm"]): x for x in rows}
        for z in rows:
            if z["arm"] != "zero":
                continue
            f = idx[z["id"], "full"]
            passed &= (not z["ok"] or f["ok"]) and (not f.get("garage") or f["ok"])
            za = z.get("events", [z])
            for j, ev in enumerate(f.get("events", [f])):
                prior = za[j] if j < len(za) else None
                if (
                    (
                        not clean_answer(ev["answer"])
                        and (not prior or clean_answer(prior["answer"]))
                    )
                    or (
                        not ev["answer"]["transition"]
                        and (not prior or prior["answer"]["transition"])
                    )
                    or (ev.get("repeat") and not (prior and prior["repeat"]))
                    or (
                        ev["answer"]["finish"] == "length"
                        and (not prior or prior["answer"]["finish"] != "length")
                    )
                ):
                    extra.append([f["id"], j])
    tiers = []
    for side in (0, 1):
        groups = {}
        for r in narr:
            if r["side"] == side:
                g = groups.setdefault(r["id"], dict(root=r["root"]))
                g[r["arm"]] = item(r, r["ok"], r["invalid"])
        require(len(groups) == 16 and len({x["root"] for x in groups.values()}) == 8, "side roster")
        report = contrast(list(groups.values()), "full", ("zero", "reverse", "random"), False)
        report["fact_reference"] = contrast(list(groups.values()), "full", ("fact",), False)[
            "contrasts"
        ]
        tiers.append(report)
    ok = bool(passed and not extra and all(t["route"] != "fail" for t in tiers))
    return dict(
        guards=bool(passed and not extra),
        new_failures=extra,
        legacy_diagnostic=legacy,
        by_side=tiers,
        ok=ok,
        tier=sum(t["route"] == "executed" for t in tiers) if ok else None,
    )
