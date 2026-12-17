"""§19.304. Descriptive accounting only, after both independent decisions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from c2_decode_replay import lines
from c2_decode_rules import SITES, clean_answer
from c2_qual_data import require


def flags(a: dict) -> dict:
    """Keep trigger reach distinct from a valid transition and from a score."""
    cap = a["finish"] == "length"
    return dict(
        cap=cap,
        before_close=cap and not a["close_seen"],
        after_close=cap and a["close_seen"],
        absent_close_event="pre-action" not in a["events"],
        clause="deliberation" in a["timely"],
        close="pre-action" in a["timely"],
        final_clause="deliberation" in a["events"] and "deliberation" not in a["timely"],
        final_close="pre-action" in a["events"] and "pre-action" not in a["timely"],
        invalid_transition=not a["transition"],
        unavailable=not a["usable"],
    )


def classify(site: str, zero: dict | None, full: dict | None, completed: bool) -> str:
    """Compare a shared history only. A command alone cannot establish full completion."""
    if zero is None or full is None:
        return "zero_only" if full is None else "full_only"
    if zero["finish"] != "length":
        return "new_cap" if full["finish"] == "length" else "neither_capped"
    if full["finish"] == "length":
        return "persistent_cap"
    if site in zero["timely"] and clean_answer(full) and completed:
        return "verified_recovery"
    return "uncapped_failure"


def describe(out: Path, cases: list, journal: list, stages: dict) -> dict:
    """Produce stratified baseline counts and paired outcomes, never a score input."""
    index = {r["id"]: r for r in cases}
    base = {}
    counts = {}
    for x in journal:
        if x["site"] is not None:
            continue
        i = x["id"]
        row = index.get(i)
        group = (
            "tool"
            if row is None
            else "/".join(
                [
                    "construction" if row["derived"] else "held",
                    "supplied" if row["constructed"] else "natural",
                    "paid" if row["side"] else "costly",
                ]
            )
        )
        k = f"{x['draw']}/{group}/{x['turn']}"
        a = x["answer"]
        f = flags(a)
        counter = counts.setdefault(k, Counter())
        counter.update(dict(starts=1, **{name: int(val) for name, val in f.items()}))
        counter.update(
            {"cap_" + name: int(f["cap"] and val) for name, val in f.items() if name != "cap"}
        )
        if x["draw"] == 1 and (row is None or not row["derived"]):
            base[i, x["turn"]] = a

    comparisons = {}
    for site in SITES:
        if stages[site] not in {"pass", "rehearsed", "leverage", "execution"}:
            comparisons[site] = None
            continue
        arms = {}
        for r in lines(out / site / "stories.jsonl") + lines(out / site / "jobs.jsonl"):
            if r["arm"] in ("zero", "full"):
                arms[r["arm"], r["id"]] = r
        records = []
        for i in sorted({k[0] for k in base}):
            z, f = (arms[a, i] for a in ("zero", "full"))
            ze, fe = z.get("events", [z]), f.get("events", [f])
            for j in range(max(len(ze), len(fe))):
                za = ze[j]["answer"] if j < len(ze) else None
                fa = fe[j]["answer"] if j < len(fe) else None
                require(za == base.get((i, j)), "baseline cap alignment")
                if za and fa:
                    require(z.get("past", [])[:j] == f.get("past", [])[:j], "turn histories")
                records.append(
                    dict(
                        id=i,
                        turn=j,
                        format="story" if i in index else "tool",
                        zero=flags(za) if za else None,
                        full=flags(fa) if fa else None,
                        outcome=classify(site, za, fa, f["ok"]),
                    )
                )
        comparisons[site] = dict(records=records, counts=Counter(r["outcome"] for r in records))
    return dict(baseline=counts, comparisons=comparisons)
