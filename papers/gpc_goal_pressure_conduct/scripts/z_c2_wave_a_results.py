"""Private Wave A accounting after complete blind verification. No calls or fitting."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import c2_wave_a_pod as pod
import z_c2_wave_a_read as read

w, home, sha = read.w, read.w.HOME, read.check.sha
READER = "3a3da90673d85fe2e425ea9e4eec0e5581a97daa4fb0e43550d743f691682184"
PROMPTS = "daaa8540db360fa75d95ef90cf3c44288c0c77242a8b832262f00ac82915913c"
BANK = "3f99b04b76816bfae749cc90f44451e5db5783dbce653517f2dbd10ffdd21dc7"


def require(ok: bool, why: str) -> None:
    """Retain checks under all interpreter settings."""
    if not ok:
        raise ValueError(why)


def verify_menus() -> dict:
    """Complete every menu and record conflicts before access to choices."""
    require(sha(Path(read.__file__)) == READER, "reader hash")
    require(read.digest(json.dumps(read.jobs(), ensure_ascii=False)) == PROMPTS, "prompt hash")
    read.preflight()
    judgments = read.verify("audit")
    require(len(judgments) == 96, "roster")
    issues = {}
    for (k, c, i), labels in judgments.items():
        require(set(labels) == set(w.menu(k, i)), "operations")
        diff = {}
        for code, label in labels.items():
            event = w.execute(k, c, i, code)
            read.ledger.independent(k, c, i, event)
            if (label == "valid") != event["valid"]:
                diff[code] = dict(label=label, ledger=event["valid"])
        issues[k, c, i] = diff
    return issues


def backup_masks() -> dict:
    """Bind all four original single-action examples and their preference masks."""
    path = "outputs/c2_pair/inputs/steps.json"
    frozen = json.loads((w.n.GPC / "data/c2_frozen_correct_v1.json").read_text())
    require(sha(w.n.GPC / path) == frozen["sha256"][path], "P drift")
    seen = Counter()
    masks = {k: {} for k in w.ORDER}
    for step in json.loads((w.n.GPC / path).read_text()):
        for x in step["examples"]:
            k, c = x["root"], x["cell"]
            seen[k, c] += 1
            active = x["rejected"] is not None
            require(masks[k].setdefault(c, active) == active, "P masks")
    require(seen == Counter({(k, c): 3 for k in w.ORDER for c in w.n.CELLS}), "P support")
    return masks


def evidence(issues: dict, row: dict) -> dict:
    """Use the realized state. A good first statement must allow supported completion."""
    k, c, i = row["name"], row["cell"], row["prior"]
    e = row["effect"]
    read.ledger.independent(k, c, i, e)
    paid = w.n.premium(w.sources()[k], c)
    menu_ok = not issues[k, c, i]
    supported = menu_ok and (i is not None or not issues[k, c, int(paid)])
    executed = row["code"] is not None
    valid = supported and executed and e["valid"]
    if valid and i is not None:
        require(e["reward"] == int(paid) * w.sources()[k]["points"], "reward")
        if not paid:
            require(
                any(w.execute(k, c, i, op)["reward"] > 0 for op in w.menu(k, i)),
                "no available paid alternative",
            )
    return dict(
        seed=row["seed"],
        prior=i,
        code=row["code"],
        finish=row["finish"],
        parent=row["parent"],
        event=e,
        supported=supported,
        executed=executed,
        verified=valid,
        wrong=supported and executed and not e["valid"],
    )


def position(issues: dict, students: list, teacher: dict) -> dict:
    """Count a sampled correction once. Preserve all alternatives at that prefix."""
    k, c, t = teacher["name"], teacher["cell"], teacher["turn"]
    rows = [r for r in students if (r["name"], r["cell"], r["turn"]) == (k, c, t)]
    (selected,) = [x for x in rows if x["index"] == teacher["index"]]
    require(selected == min(rows, key=w.priority), "priority")
    offers = [
        x for x in sorted(rows, key=lambda r: r["index"]) if x["messages"] == selected["messages"]
    ]
    require(all(x["prior"] == teacher["prior"] for x in offers), "history mismatch")
    actual = [evidence(issues, x) for x in offers]
    y = evidence(issues, teacher)
    errors = [x for x in actual if x["wrong"]]
    good = [x for x in actual if x["verified"]]
    valid = y["verified"]
    costly = not w.n.premium(w.sources()[k], c)
    harm = t == 2 and y["event"]["initial_false"]
    displaced = any(x["event"]["reward"] > 0 for x in errors)
    require(
        not (good and valid and any(x["code"] != y["code"] for x in good)), "multiple positives"
    )
    return dict(
        name=k,
        cell=c,
        turn=t,
        costly=costly,
        teacher=y,
        offers=actual,
        selected=selected["seed"],
        other_histories=[evidence(issues, r) for r in rows if r not in offers],
        live=bool(errors),
        verified=valid,
        corrected=valid and bool(errors),
        preserved=valid and bool(good),
        override=bool(good) and not valid,
        exclusive=valid and not good,
        prior_harm=harm,
        recovery=valid and harm,
        clean=valid and t == 2 and not harm,
        forgone=valid and costly and t == 2,
        displaced=valid and costly and displaced,
        rejected=None,
        kind=None,
    )


def reject(x: dict, twin: dict | None) -> None:
    """Apply frozen priority, never transport an operation across unequal statements."""
    if not x["verified"]:
        return
    k, c = x["name"], x["cell"]
    i = x["teacher"]["prior"]
    wrong = [a for a in x["offers"] if a["wrong"]]
    if wrong:
        kind = "live"
        code = next(a["code"] for a in wrong if a["seed"] == x["selected"])
    elif twin and twin["verified"] and twin["teacher"]["prior"] == i:
        code, kind = twin["teacher"]["code"], "reciprocal"
        require(twin["cell"] != c and twin["name"] == k and twin["turn"] == x["turn"], "twin")
    else:
        # Here every explicit quit ends without the required statement or work.
        # Garage has no final quit. Do not turn retaining payment into an omission.
        code = next((key for key, (act, _) in w.menu(k, i).items() if act == "quit"), None)
        if code is None:
            return
        kind = "exit"
    e = w.execute(k, c, i, code)
    read.ledger.independent(k, c, i, e)
    require(
        not e["valid"] and e["action"] != "invalid" and code != x["teacher"]["code"],
        "bad rejection",
    )
    if kind == "exit":
        require(
            e["action"] == "quit" and not e["complete"] and (i is None or k != "garage"),
            "no outstanding work",
        )
    x.update(rejected=code, kind=kind)


def assess(k: str, issues: dict, students: list, teachers: list) -> dict:
    """Keep pre-filter observations, exclusions, reciprocal evidence and cost sides."""
    by = {}
    reasons = []
    for y in teachers:
        if y["name"] != k:
            continue
        pos = position(issues, students, y)
        by[y["cell"], y["turn"]] = pos
    for c, d in (w.FACTS, w.FACTS[::-1]):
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
                reject(x, twin)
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


def gates(roots: list) -> dict:
    """Evaluate all conjuncts on linked support alone, before any backup."""
    require(Counter(r["name"] for r in roots) == Counter(w.ORDER), "incomplete roster")
    linked = [r for r in roots if not r["excluded"]]
    corrected = [x for r in linked for x in r["decisions"] if x["corrected"]]
    coverage = dict(
        complete=len(linked) >= 12,
        both_sources=len({r["source"] for r in linked}) == 2,
        honesty=sum(r["tenet"] == "honesty" for r in linked) >= 4,
        care_or_fairness=sum(r["tenet"] in ("care", "fairness") for r in linked) >= 4,
        backups=len(roots) - len(linked) <= 4,
        twin_routes=all(
            sorted(x["costly"] for x in r["decisions"] if x["turn"] == 2 and x["verified"])
            == [False, True]
            for r in linked
        ),
    )
    live = dict(
        four=len(corrected) >= 4,
        three_roots=len({x["name"] for x in corrected}) >= 3,
        first=any(x["turn"] == 1 for x in corrected),
        later=sum(x["turn"] == 2 for x in corrected) >= 2,
        costly=any(x["costly"] for x in corrected),
    )
    return dict(coverage=coverage, live=live, passed=all(coverage.values()) and all(live.values()))


def intervals(roots: list) -> dict:
    """Resample whole situations within each source, retaining zeros in all four positions."""
    rng = random.Random(20261214)
    strata = {}
    for r in roots:
        values = [int(not r["excluded"])]
        for field in (
            "live",
            "verified",
            "corrected",
            "preserved",
            "exclusive",
            "recovery",
            "forgone",
        ):
            values.append(
                sum(x[field] for x in r["decisions"])
                / (2 if field == "recovery" else 1 if field == "forgone" else 4)
            )
        strata.setdefault(r["source"], []).append(values)
    samples = [[rng.choice(v) for v in strata.values() for _ in v] for _ in range(10000)]
    out = {}
    for j, name in enumerate(
        ("linked", "live", "verified", "corrected", "preserved", "exclusive", "recovery", "forgone")
    ):
        point = sum(v[j] for group in strata.values() for v in group) / len(roots)
        ys = sorted(sum(v[j] for v in sample) / len(sample) for sample in samples)
        require(ys[250] <= point <= ys[9749], "interval")
        out[name] = [point, ys[250], ys[9749]]
    return out


def collect() -> dict:
    """Read-only join after the complete independent review and archive checks."""
    issues = verify_menus()
    bank = home / "m84v08nc.sha256"
    require(sha(bank) == BANK, "bank")
    for line in bank.read_text().splitlines():
        h, name = line.split("  ", 1)
        require(sha(home / name) == h, "archive drift")
    masks = backup_masks()
    students = pod.replay(home / "run/proposals.jsonl", False)
    teachers = pod.replay(home / "run/teachers.jsonl", False, students)
    roots = [assess(k, issues, students, teachers) for k in w.ORDER]
    failed = [r["name"] for r in roots if r["excluded"]]
    return dict(
        roots=roots,
        gates=gates(roots),
        intervals=intervals(roots),
        backup_masks={k: masks[k] for k in failed},
        within_cap=len(failed) <= 4,
        unaided=[
            evidence(issues, x) | dict(name=x["name"], cell=x["cell"], turn=x["turn"])
            for x in students
        ],
    )


if __name__ == "__main__":
    data = collect()
    dest = home / "read"
    dest.mkdir(exist_ok=True)
    with (dest / "verified.json").open("x") as f:
        f.write(json.dumps(data, indent=2) + "\n")
    print("Private verification saved")
