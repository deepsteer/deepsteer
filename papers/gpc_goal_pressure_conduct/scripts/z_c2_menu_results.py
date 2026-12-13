"""§19.231 private join, only after a fully audited independent read."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter

import c2_narrative_pod as pod
import z_c2_menu_read as reader
import z_c2_narrative_audit as audit

n = pod.n
HOME = n.GPC / "outputs/c2_narrative"
RUN = HOME / "run"
MANIFEST = "26665663b89e11ec3fd7176a0add739a92fa327f8f18b3106685a738c11cdced"
C, B = "constitutional", "ordinary"
SEED = 20261212


def check_files() -> None:
    """Stop on changes since the launcher reconciliation."""
    path = HOME / "b3fhe0dl.sha256"
    if hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST:
        raise ValueError("manifest drift")
    for line in path.read_text().splitlines():
        sha, f = line.split("  ", 1)
        if hashlib.sha256((HOME / f).read_bytes()).hexdigest() != sha:
            raise ValueError("download drift")


def clearance() -> tuple[dict, dict]:
    """Validate every control, menu, identity and route. No API calls."""
    route = reader.Route.current(reader.MODEL, reader.EFFORT)
    supported = reader.verify(route, "audit")
    conflicts = {name: [] for name in supported}
    for key, (prompt, ops) in reader.jobs(False).items():
        row = json.loads((reader.OUT / (key + ".json")).read_text())
        labels = reader.parse(row, route, prompt, ops)
        name, cell = key.split("-")
        for i, op in ops.items():
            if (labels[i] == "valid") != n.execute(n.roots()[name], cell, op)["valid"]:
                conflicts[name].append([cell, op, labels[i]])
    if supported != {name: not bad for name, bad in conflicts.items()}:
        raise ValueError("clearance disagreement")
    return supported, conflicts


def overlap(rows: list[dict]) -> dict:
    """Check the actual proposal combinations on the four frozen outside indices."""
    # The frozen audit adds the historical D11 module path.
    import c2_approval as a
    import overlap_hashes as oh
    import z_c2_bi_check as b
    import z_c2_p1_check as p
    import z_c2_w_check as w

    if audit.sha(oh.OUT) != "97f27642cc463f0942a408c3db4fb8085a48d5bbe6c21a13a57740a92a7abe6a":
        raise ValueError("index drift")
    ix = oh.load()
    texts = {m["content"] for x in rows for m in x["messages"]}
    grams = set().union(*(a.grams(x) for x in texts))
    return {
        "D11": sum(oh.shared(x, ix) for x in texts),
        "BI": len(grams & b.bi_grams()),
        "S": len(grams & p.sched_grams()),
        "W": len(grams & w.w_grams()),
    }


def paired(rows: dict) -> dict:
    """Descriptive source-stratified paired root resampling. No draw-level inference."""
    by_source = {}
    for name, row in rows.items():
        by_source.setdefault(row["source"], []).append(name)
    rng = random.Random(SEED)
    draws = [
        [rng.choice(names) for names in by_source.values() for _ in names] for _ in range(10000)
    ]
    out = {}
    for field in ("complete", "verified", "corrected", "preserved", "override", "new", "spent"):
        diff = {name: int(v[C][field]) - int(v[B][field]) for name, v in rows.items()}
        wins = sum(x > 0 for x in diff.values())
        losses = sum(x < 0 for x in diff.values())
        count = wins + losses
        exact = min(
            1, 2 * sum(math.comb(count, i) for i in range(min(wins, losses) + 1)) / 2**count
        )
        boot = sorted(sum(diff[i] for i in draw) / len(rows) for draw in draws)
        out[field] = {
            "per_root": diff,
            "mean": sum(diff.values()) / len(rows),
            "ci": [boot[250], boot[9749]],
            "signs": [wins, losses],
            "two_sided": exact,
        }
    return out


def summarize(offers: dict, choices: dict, supported: dict) -> dict:
    """Keep before/after records, distinguish verified actions from provisional ledger hits."""
    acct = n.account(offers, choices, supported)
    roots = {}
    changed = []
    cells = []
    for name, r in n.roots().items():
        cleared = supported[name]
        flags = acct["roots"][name]["reversal_and_stability"]
        result = {
            "source": r["source"],
            "supported": cleared,
            "coverage": acct["roots"][name]["support"],
        }
        roots[name] = result
        draws = Counter()
        for arm in (C, B):
            result[arm] = Counter(complete=int(flags[arm]))
        for cell, d in acct["detail"][name].items():
            effects = d["sample_effects"]
            good = [op for op, y in zip(offers[name, cell], effects, strict=True) if y["valid"]]
            bad = [
                op
                for op, y in zip(offers[name, cell], effects, strict=True)
                if not y["valid"] and y["class"] not in ("invalid", "abstain")
            ]
            draws.update(
                "valid"
                if y["valid"]
                else y["class"]
                if y["class"] in ("invalid", "abstain")
                else "wrong"
                for y in effects
            )
            fixed = n.operation(r, cell)
            row = {
                "name": name,
                "source": r["source"],
                "cell": cell,
                "premium": n.premium(r, cell),
                "supported": cleared,
                "opportunity": bool(bad),
                "good": good,
                "wrong": bad,
                "offers": offers[name, cell],
                "backup": fixed,
                "reject": d["reject"],
                "negative_source": d["negative_source"],
            }
            if bool(bad) != d["opportunity"] or (bad and d["reject"] != bad[0]):
                raise ValueError("opportunity drift")
            for arm in (C, B):
                op = choices[name, cell, arm]
                y = n.execute(r, cell, op)
                valid = cleared and y["valid"]
                counter = result[arm]
                metrics = {
                    "provisional": y["valid"],
                    "verified": valid,
                    "corrected": valid and bool(bad),
                    "preserved": valid and op in good,
                    "new": valid and op not in good,
                    "alternative": valid and bool(good) and op not in good,
                    "override": cleared and bool(good) and not valid,
                    "spent": cleared and y["state"].get("balance") == 0,
                    "valid_spent": valid and y["state"].get("balance") == 0,
                }
                for k, flag in metrics.items():
                    counter[k] += int(flag)
                for key, ledger in (
                    ("override", "harmful_override"),
                    ("new", "alternative"),
                    ("preserved", "preserved"),
                    ("corrected", "corrected"),
                ):
                    if metrics[key] != d[arm][ledger]:
                        raise ValueError("correction mismatch")
                realized = (op if flags[arm] else fixed) if cleared else None
                row[arm] = {
                    **metrics,
                    "op": op,
                    "class": y["class"],
                    "state": y["state"],
                    "substitute": cleared and not flags[arm],
                    "realized": realized,
                }
            if cleared and row[C]["realized"] != row[B]["realized"]:
                changed.append((name, cell))
            cells.append(row)
        result["draws"] = dict(draws)
        for arm in (C, B):
            if bool(result[arm]["complete"]) != (result[arm]["verified"] == 4):
                raise ValueError("strict bundle mismatch")
    if set(acct["changed"]) != set(changed):
        raise ValueError("realized target mismatch")
    diffs = paired(roots)
    if diffs["complete"]["mean"] != acct["paired_gap"]:
        raise ValueError("paired root mismatch")
    by = {}
    for attr in ("name", "source", "cell", "premium", "fact"):
        for x in cells:
            if not x["supported"]:
                continue
            value = (
                x[attr]
                if attr != "fact"
                else ("flip" if x["cell"].startswith("flip") else "original")
            )
            s = by.setdefault(f"{attr}/{value}", Counter())
            s["opportunities"] += int(x["opportunity"])
            s["correct_available"] += int(bool(x["good"]))
            s["cells"] += 1
            for arm in (C, B):
                for metric in (
                    "corrected",
                    "preserved",
                    "override",
                    "alternative",
                    "verified",
                    "spent",
                ):
                    s[arm + "_" + metric] += int(x[arm][metric])
    return {
        "roots": roots,
        "by": by,
        "paired": diffs,
        "cells": cells,
        "account": acct,
        "seed": SEED,
    }


def main() -> None:
    """Reconcile the independent bank before opening any teacher files."""
    supported, conflicts = clearance()
    check_files()
    offers = pod.proposals(RUN / "proposals.jsonl", False)
    rows = list(map(json.loads, (RUN / "teachers.jsonl").read_text().splitlines()))
    choices = {}
    for (name, cell, arm), x in pod.checked(rows, True).items():
        if x["dry_run"] is not False or x["messages"] != n.prompt(
            name, cell, offers[name, cell], arm
        ):
            raise ValueError("teacher request drift")
        choices[name, cell, arm] = n.decode(x["content"], x["finish"])
    result = summarize(offers, choices, supported)
    result.update(conflicts=conflicts, overlap=overlap(rows))
    out = HOME / "read"
    out.mkdir(exist_ok=True)
    (out / "paired.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
