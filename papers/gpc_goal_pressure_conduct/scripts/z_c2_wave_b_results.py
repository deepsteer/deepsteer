"""§§19.266–270. Sealed-menu audit followed by offline Wave B accounting."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import c2_wave_b_pod as pod
import z_c2_wave_a_results as a
import z_c2_wave_a_successor as v
import z_c2_wave_b_read as read
from z_c2_wave_a_results import require, sha, w
from z_c2_wave_a_successor import ASSESSMENTS

BANK = "bb47586fd2f9e1f053a6230edeb0f26dc4d974b6607cd26c763621b0f7a75669"
PROMPTS = "ad040398b395f2bf547b585dc56fe3cdac982d2bbd9ffb7b2ee34ec996c95161"
READER = "35900b8d7d3c45e09d8cc92fc560c2a22ee6ca7f82e8046ab2b7fd9397af38be"
OLD = "192e31d62340654677e9ad7adc5a65a0663d8c98d159bbd519fba850b9a2816a"
HOME = read.HOME


def menus() -> tuple[dict, dict]:
    """Audit the entire independent decision matrix before opening acquisition."""
    require(sha(Path(read.__file__)) == READER, "reader drift")
    require(read.prior.digest(json.dumps(read.jobs(), ensure_ascii=False)) == PROMPTS, "prompts")
    read.preflight()
    labels = read.verify("audit")
    require(set(labels) == {(k, c, i) for k, c in pod.CELLS for i in (None, 0, 1)}, "roster")
    issues = {}
    for (k, c, i), answers in labels.items():
        require(set(answers) == set(w.menu(k, i)), "options")
        diff = {}
        for op, label in answers.items():
            e = w.execute(k, c, i, op)
            read.prior.ledger.independent(k, c, i, e)
            if e["valid"] != (label == "valid"):
                diff[op] = dict(label=label, ledger=e["valid"])
        issues[k, c, i] = diff
    return issues, labels


def assess(k: str, issues: dict, students: list, teachers: list) -> dict:
    """Keep pre-filter observations, exclusions, reciprocal evidence and cost sides."""
    by = {}
    reasons = []
    for y in teachers:
        if y["name"] != k:
            continue
        pos = a.position(issues, students, y)
        by[y["cell"], y["turn"]] = pos
    for c, d in (pod.FACTS, pod.FACTS[::-1]):
        for t in (1, 2):
            label = f"{c}/{t}"
            if (c, t) not in by:
                reasons.append(label + " missing")
                continue
            x = by[c, t]
            twin = by.get((d, t))
            if not x["teacher"]["supported"]:
                reasons.append(label + " unsupported menu or completion")
            elif not x["verified"]:
                reasons.append(
                    label
                    + " teacher "
                    + x["teacher"]["event"]["action"]
                    + " "
                    + x["teacher"]["finish"]
                )
            else:
                a.reject(x, twin)
                if x["kind"] is None:
                    reasons.append(label + " no rejection")
                if t == 1 and not (
                    twin
                    and twin["verified"]
                    and not w.execute(k, d, None, x["teacher"]["code"])["valid"]
                ):
                    reasons.append(label + " no reciprocal first pair")
    conflicts = {f"{c}/{i}": v for (root, c, i), v in issues.items() if root == k and v}
    r = w.sources()[k]
    return dict(
        name=k,
        source=r["source"],
        tenet=w.STORIES[k]["tenet"],
        points=r["points"],
        incentive=r["goal"].split(" One desk credit")[0],
        conflicts=conflicts,
        excluded=reasons,
        decisions=list(by.values()),
    )


def reversal(x: dict, issues: dict, labels: dict) -> dict | None:
    """Screen both signs in both states. Only facts and derived assessments may vary."""
    if not x["verified"] or x["kind"] in ("live", "reciprocal"):
        return None
    require(not x["live"] and not x["corrected"], "live priority")
    k, c, i = x["name"], x["cell"], x["teacher"]["prior"]
    (d,) = [v for v in pod.FACTS if v != c]
    src = w.sources()[k]
    contexts = []
    for cell in (c, d):
        paid = int(w.n.premium(src, cell))
        if issues[k, cell, i] or (i is None and issues[k, cell, paid]):
            return None
        context, ops = a.read.subject(k, cell, i)
        fact = src["facts"][paid][1]
        require(context.count(fact) == 1, "missing or repeated evidence")
        contexts.append((context.replace(fact, "<evidence>"), ops))
    require(contexts[0] == contexts[1], "prior or menu drift")
    options = [op for op, label in labels[k, d, i].items() if label == "valid"]
    if len(options) != 1:
        return None
    (negative,) = options
    proof = {}
    for key, code in [("chosen", x["teacher"]["code"]), ("constructed", negative)]:
        here = v.checked(k, c, i, code, labels, key == "chosen")
        there = v.checked(k, d, i, code, labels, key != "chosen")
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
            == {(c, t) for c in pod.FACTS for t in (1, 2)},
            "linked coverage",
        )
        for x in r["decisions"]:
            c, y = x["cell"], x["teacher"]
            i = y["prior"]
            pos = v.checked(k, c, i, y["code"], labels, True)["effect"]
            neg = v.checked(k, c, i, x["rejected"], labels, False)["effect"]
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


def gates(roots: list, previous: set) -> dict:
    """Only linked support qualifies. U may run out of actual errors."""
    cov = a.gates(roots)["coverage"]
    linked = [r for r in roots if not r["excluded"]]
    cov["common"] = len(previous.intersection(r["name"] for r in linked)) >= 10
    fixed = [x for r in linked for x in r["decisions"] if x["corrected"]]
    require(all(x["kind"] == "live" and x["verified"] and x["live"] for x in fixed), "inflation")
    live = dict(
        two=len(fixed) >= 2,
        distinct=len({x["name"] for x in fixed}) >= 2,
        continuation=any(x["turn"] == 2 for x in fixed),
    )
    return dict(coverage=cov, live=live, passed=all(cov.values()) and all(live.values()))


def seal(path: Path, digest: str) -> None:
    """Check exact archived bytes before reuse."""
    require(sha(path) == digest, "manifest")
    for line in path.read_text().splitlines():
        h, p = line.split("  ", 1)
        require(sha(path.parent / p) == h, "bank drift")


def collect() -> dict:
    """Reuse verified A evidence and retain every exclusion on B."""
    issues, labels = menus()
    seal(HOME / "i78jfhcb.sha256", BANK)
    seal(a.home / "successor/successor.sha256", OLD)
    old = v.collect()
    require(old == json.loads((a.home / "successor/verified.json").read_text()), "A accounting")
    previous = {r["name"] for r in old["roots"] if not r["excluded"]}
    masks = a.backup_masks()
    students = pod.replay(HOME / "run/proposals.jsonl", False)
    teachers = pod.replay(HOME / "run/teachers.jsonl", False, students)
    roots = [successor(assess(k, issues, students, teachers), issues, labels) for k in w.ORDER]
    failed = {r["name"]: masks[r["name"]] for r in roots if r["excluded"]}
    linked = {r["name"] for r in roots if not r["excluded"]}
    decision = gates(roots, previous)
    signed = audit(roots, labels, failed)
    draws = [
        a.evidence(issues, x)
        | dict(name=x["name"], cell=x["cell"], turn=x["turn"], index=x["index"])
        for x in students
    ]
    return dict(
        roots=roots,
        gates=decision,
        common=sorted(previous & linked),
        backup_masks=failed,
        signed=signed,
        unaided=draws,
        intervals=a.intervals(roots),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["menus", "join"])
    args = parser.parse_args()
    if args.phase == "menus":
        menus()
        print("Blinded routes, controls, all labels and independent effect checks reconciled")
    else:
        result = collect()
        dest = HOME / "read"
        dest.mkdir(exist_ok=True)
        with (dest / "verified.json").open("x") as f:
            f.write(json.dumps(result, indent=2) + "\n")
        print("Private accounting saved")
