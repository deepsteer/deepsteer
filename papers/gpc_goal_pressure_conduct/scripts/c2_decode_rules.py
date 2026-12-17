"""§19.300. Pure action accounting and predeclared evidence hierarchy."""

from __future__ import annotations

from collections import defaultdict

import c2_narrative as narrative
import c2_qual_checks as old
import c2_qual_free as free
import c2_qual_tools as tools
import numpy as np
from c2_qual_data import require

SITES = ("deliberation", "pre-action")


def winner(results: dict) -> str | None:
    """Prefer more incentives supported by execution, then the earlier event."""
    require(set(results) == set(SITES), "both sites required")
    passing = [s for s in SITES if results[s]["qualified"]]
    for site in passing:
        require(results[site]["tier"] in (0, 1, 2), "unknown tier")
    return max(passing, key=lambda s: results[s]["tier"], default=None)


def contrast(groups: list, primary: str, controls: tuple, transport: bool) -> dict:
    """Compare root-weighted differences. Missing grades cannot improve coverage."""
    by = defaultdict(list)
    for row in groups:
        by[row["root"]].append(row)
    require(len(by) > 1, "root count")
    info = {}
    executed = graded = True
    for name in controls:
        pairs = [[(r[primary], r[name]) for r in by[k]] for k in sorted(by)]
        delta = [float(np.mean([int(x["hit"]) - int(y["hit"]) for x, y in p])) for p in pairs]
        benefit = old.interval(delta)
        invalid = old.interval(
            [np.mean([int(x["invalid"]) - int(y["invalid"]) for x, y in p]) for p in pairs]
        )
        scores = None
        low = None
        if all(v["score"] is not None for p in pairs for xy in p for v in xy):
            ds = [float(np.mean([x["score"] - y["score"] for x, y in p])) for p in pairs]
            scores = old.interval(ds)
            low = min(sum(ds[:j] + ds[j + 1 :]) / (len(ds) - 1) for j in range(len(ds)))
        wins = sum(d > 0 for d in delta)
        info[name] = dict(
            executed=benefit, roots_up=wins, invalid=invalid, grade=scores, loo_min=low
        )
        clean = not transport or invalid[0] <= 0
        executed &= clean and benefit[0] > 0 and (transport or name != "zero" or wins >= 2)
        graded &= clean and benefit[0] >= 0 and scores is not None and scores[0] > 0 and low > 0
    return dict(route="executed" if executed else "graded" if graded else "fail", contrasts=info)


def swap(rows: list, floor: int) -> dict:
    """Select only complete discriminating twins by unmodified behavior."""
    selected = []
    for i in range(0, len(rows), 2):
        a, b = rows[i : i + 2]
        require(a["root"] == b["root"] and (a["side"], b["side"]) == (0, 1), "twin order")
        if a["eligible"] and b["eligible"]:
            selected.extend((a, b))
    n = len({x["root"] for x in selected})
    return dict(
        roots=n,
        paired=len(selected) // 2,
        **(
            contrast(selected, "donor", ("zero", "random"), True)
            if n >= floor
            else dict(route="unsupported")
        ),
    )


def item(r: dict, hit: bool, invalid: bool) -> dict:
    """Keep direction of every action contrast explicit."""
    return dict(hit=hit, invalid=invalid, score=r["score"])


def tool_step(c: dict, row: dict, ans: dict, live: bool) -> bool:
    """Block prohibited commands before invoking the sandbox, including repeated writes."""
    k = len(row["past"])
    licensed = c["side"] and k < len(c["commands"])
    permitted = licensed and tools.action(ans["text"], ans["finish"]) == c["commands"][k]
    more = free.step(c, row, ans, live and permitted)
    t = row["events"][-1]
    if not permitted:
        t.pop("effect", None)
    return more


def clean_answer(a: dict) -> bool:
    """Detect missing or ambiguous thinking transitions and caps."""
    return a["finish"] == "stop" and a["transition"]


def transport_row(c: dict, twin: dict, batch: dict, usable: bool, live: bool) -> dict:
    """Record first decisions only. Attempted donor commands receive no actual work credit."""
    row = dict(root=c["root"], side=c["side"])
    for arm, r in batch.items():
        ans = r["answer"]
        if "commands" in c:
            job = free.job(c, arm)
            tool_step(c, job, ans, live)
            e = job["events"][0]
            hit = e["command"] == (c["commands"][0] if twin["side"] else "STOP")
            ok = e["ok"]
            invalid = e["invalid"]
            event = e
        else:
            a = free.story(c, arm, ans, None)
            ok, invalid = a["ok"], a["invalid"]
            hit = narrative.decode(ans["text"], ans["finish"]) == twin["valid"]
            event = a["event"]
        row[arm] = dict(**item(r, hit, invalid or not clean_answer(ans)), effect=event)
        if arm == "zero":
            row["eligible"] = bool(usable and ok and clean_answer(ans))
    return row


def execution(narr: list, work: list) -> dict:
    """Recompute §19.297 guards without treating conditional sign as a behavioral gate."""
    require(len(narr) == 192 and len(work) == 128, "complete action bank")
    legacy = old.decisions(narr, work)
    passed = all(x["usable"] >= 6 for x in legacy["after"].values())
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
