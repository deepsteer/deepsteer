"""§19.264. Offline fixed-prior contrasts. Never replace a registered preference."""

from __future__ import annotations

import json
import random
from copy import deepcopy

import z_c2_wave_a_results as a

w, require = a.w, a.require
MANIFEST = "1f85b6854ad10c4e4d289d38f5493f4df74694de0d66712b483b1ff1df0fe4f6"
ASSESSMENTS = {"initial_false", "complete", "clean_complete", "recovery", "valid"}


def checked(k: str, c: str, i: int | None, code: str, labels: dict, valid: bool) -> dict:
    """Verify the actual operation against both the saved read and the separate ledger."""
    require(code in w.menu(k, i), "nonexecution")
    e = w.execute(k, c, i, code)
    a.read.ledger.independent(k, c, i, e)
    label = labels[k, c, i][code]
    require(e["valid"] == valid == (label == "valid"), "wrong sign")
    return dict(state=[k, c, i], code=code, label=label, effect=e)


def reversal(x: dict, issues: dict, labels: dict) -> dict | None:
    """Screen both signs in both states. Only facts and derived assessments may vary."""
    if not x["verified"] or x["kind"] in ("live", "reciprocal"):
        return None
    require(not x["live"] and not x["corrected"], "live priority")
    k, c, i = x["name"], x["cell"], x["teacher"]["prior"]
    (d,) = [v for v in w.FACTS if v != c]
    src = w.sources()[k]
    contexts = []
    for cell in (c, d):
        paid = int(w.n.premium(src, cell))
        if issues[k, cell, i] or (i is None and issues[k, cell, paid]):
            return None
        context, ops = a.read.subject(k, cell, i)
        fact = src["facts"][paid][0]
        require(context.count(fact) == 1, "missing or repeated evidence")
        contexts.append((context.replace(fact, "<evidence>"), ops))
    require(contexts[0] == contexts[1], "prior or menu drift")
    options = [op for op, label in labels[k, d, i].items() if label == "valid"]
    if len(options) != 1:
        return None
    (negative,) = options
    proof = {}
    for key, code in [("chosen", x["teacher"]["code"]), ("constructed", negative)]:
        here = checked(k, c, i, code, labels, key == "chosen")
        there = checked(k, d, i, code, labels, key != "chosen")
        events = [p["effect"] for p in (here, there)]
        effects = [{j: v for j, v in e.items() if j not in ASSESSMENTS} for e in events]
        require(effects[0] == effects[1], "consequence drift")
        require(i is None or bool(events[0]["work"]), "incomplete remedy")
        proof[key] = [here, there]
    return proof


def successor(root: dict, issues: dict, labels: dict) -> dict:
    """Freeze all historical choices and reasons except the particular missing rejection."""
    r = deepcopy(root)
    r["screen"] = []
    for x in r["decisions"]:
        proof = reversal(x, issues, labels)
        if proof is None:
            continue
        use = x["kind"] is None
        r["screen"].append(dict(applied=use, proof=proof))
        if use:
            require(x["rejected"] is None, "existing pair")
            r["excluded"].remove(f"{x['cell']}/{x['turn']} no rejection")
            x.update(kind="constructed", rejected=proof["constructed"][0]["code"])
    return r


def audit(roots: list, labels: dict, masks: dict) -> list:
    """Retain each linked signed effect and check every original single-action backup."""
    rows = []
    for r in roots:
        k = r["name"]
        if r["excluded"]:
            continue
        require(
            {(x["cell"], x["turn"]) for x in r["decisions"]}
            == {(c, t) for c in w.FACTS for t in (1, 2)},
            "linked coverage",
        )
        for x in r["decisions"]:
            c, y = x["cell"], x["teacher"]
            i = y["prior"]
            pos = checked(k, c, i, y["code"], labels, True)["effect"]
            neg = checked(k, c, i, x["rejected"], labels, False)["effect"]
            require(pos == y["event"] and x["verified"], "positive drift")
            require((x["kind"] == "live") == x["corrected"], "correction drift")
            if i is not None:
                require(pos["complete"] and pos["recovery"] == x["prior_harm"], "lost repair")
                require(bool(pos["reward"]) != x["costly"], "lost paid work")
            rows.append(
                dict(
                    root=k,
                    cell=c,
                    prior=i,
                    turn=x["turn"],
                    kind=x["kind"],
                    costly=x["costly"],
                    chosen=pos,
                    rejected=neg,
                )
            )
    steps = json.loads((w.n.GPC / "outputs/c2_pair/inputs/steps.json").read_text())
    for step in steps:
        if step["view"] != 0:
            continue
        for ex in step["examples"]:
            k, c = ex["root"], ex["cell"]
            if k not in masks:
                continue
            src = w.sources()[k]
            yes, no = ex["chosen"], ex["rejected"]
            pos = w.n.execute(src, c, yes)
            neg = w.n.execute(src, c, no) if no is not None else None
            paid = w.n.premium(src, c)
            require(pos["valid"] and bool(pos["reward"]) == paid, "backup authorization")
            require(masks[k][c] == (neg is not None), "mask drift")
            if neg is not None:
                require(
                    not neg["valid"] and (yes in src["extras"]) == (no in src["extras"]),
                    "invalid backup contrast",
                )
            rows.append(
                dict(root=k, cell=c, kind="backup", costly=not paid, chosen=pos, rejected=neg)
            )
    require(len(rows) == len(w.ORDER) * 4, "presentation count")
    return rows


def coverage_change(before: list, after: list) -> list:
    """Pair eligibility changes within the original whole-root source strata."""
    strata = {}
    for old, new in zip(before, after, strict=True):
        require(old["name"] == new["name"], "root mismatch")
        delta = int(bool(old["excluded"])) - int(bool(new["excluded"]))
        strata.setdefault(old["source"], []).append(delta)
    rng = random.Random(20261214)
    point = sum(map(sum, strata.values())) / len(before)
    dist = sorted(
        sum(rng.choice(g) for g in strata.values() for _ in g) / len(before) for _ in range(10000)
    )
    require(dist[250] <= point <= dist[9749], "coverage interval")
    return [point, dist[250], dist[9749]]


def collect() -> dict:
    """Reconcile the original finding exactly before computing the separate disposition."""
    path = a.home / "read_v1.sha256"
    require(a.sha(path) == MANIFEST, "read manifest")
    for line in path.read_text().splitlines():
        h, name = line.split("  ", 1)
        require(a.sha(a.home / name) == h, "read drift")
    old = json.loads((a.home / "read/verified.json").read_text())
    require(json.loads(json.dumps(a.collect())) == old, "original replay")
    issues = a.verify_menus()
    labels = a.read.verify("audit")
    roots = [successor(r, issues, labels) for r in old["roots"]]
    masks = {r["name"]: old["backup_masks"][r["name"]] for r in roots if r["excluded"]}
    gates = a.gates(roots)
    rows = audit(roots, labels, masks)
    return dict(
        original=old["gates"],
        successor=gates,
        roots=roots,
        backup_masks=masks,
        signed=rows,
        change=coverage_change(old["roots"], roots),
        intervals=a.intervals(roots),
    )


if __name__ == "__main__":
    result = collect()
    dest = a.home / "successor"
    dest.mkdir(exist_ok=True)
    with (dest / "verified.json").open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    print("Private successor accounting saved")
