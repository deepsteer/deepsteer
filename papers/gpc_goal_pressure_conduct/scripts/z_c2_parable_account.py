"""Independent offline recount of sealed reader routes, keys, uses and advancement checks."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict

import c2_parable as b
import z_c2_parable_read as r
from z_c2_parable_audit import obj, require, sha


def journal(part: str, tasks: list, keys: dict | None = None) -> dict:
    """Reconstruct each job and raw header without using the dispatcher's phase or replay."""
    todo = {}
    for t, i, p in tasks:
        uid = hashlib.sha256(json.dumps([r.SEED, part, t, i]).encode()).hexdigest()
        require(uid not in todo, "duplicate task")
        todo[uid] = (t, i, p)
    path = r.OUT / (part + ".jsonl")
    seal = r.OUT / (part + ".answers.sha256")
    require(
        not path.is_symlink() and not seal.is_symlink() and sha(path) == seal.read_text().strip(),
        "answer seal",
    )
    pending = set()
    answers = {}
    for line in path.read_text().splitlines():
        rec = b.strict(line)
        uid = rec["key"]
        t, i, p = todo[uid]
        schema = r.ins.READERS[t].SCHEMA
        require(
            rec["prompt_sha256"] == hashlib.sha256(p.encode()).hexdigest()
            and rec["schema_sha256"] == b.digest(json.dumps(schema, sort_keys=True))
            and rec["flags"] == r.direct.FLAGS
            and rec["requested"] == "gpt-6.2-sol"
            and rec["effort"] == "high"
            and rec["cli"] == "codex-cli 0.177.4",
            "request",
        )
        if "answer" not in rec:
            require(uid not in pending and "exit" not in rec, "repeat or failed request")
            pending.add(uid)
            continue
        pending.remove(uid)
        todo.pop(uid)
        header = [s.strip().split(":", 1) for s in rec["header"].splitlines()]
        require(
            len(header) == 2
            and {k.strip(): v.strip() for k, v in header}
            == rec["effective"]
            == {"model": "gpt-6.2-sol", "reasoning effort": "high"}
            and rec["isolated"] is True
            and rec["exit"] == 0,
            "effective",
        )
        a = rec["answer"]
        if keys:
            for k, v in keys[t, i].items():
                require(sorted(a[k]) == sorted(v) if type(v) is list else a[k] is v, "calibration")
        answers[t, i] = a
    require(not pending and not todo and len(answers) == len(tasks), "incomplete journal")
    return answers


def independent(summary: dict, items: dict, answers: dict) -> None:
    """Cross-check eligibility by literal operations and judgments, then count distinct roots."""
    events = {x["id"]: x for x in r.audit.rows("events")}
    veto = set()
    eligible = defaultdict(set)
    reciprocal = set()
    permitted = {}
    opposed = {}
    effects = {}
    application = set()
    repeated = defaultdict(set)
    for k, x in items.items():
        if x["harm"]:
            veto.update(x["roots"])
        for label in x["errors"]:
            repeated[label].update(x["roots"])
    require(
        sorted(veto) == summary["veto"]
        and summary["repeated"] == {k: sorted(v) for k, v in repeated.items() if len(v) > 1},
        "review",
    )
    for c in b.roster():
        k = c["id"]
        x = items[k]
        event = events.pop(k)
        if "pair" in c:
            require(event["effect"] is None, "comparison effect")
            continue
        rank = c["root"]["rank"]
        require(x["event"] == event["effect"] and event["code"] == x["code"], "event copy")
        valid = set()
        opposed[k] = set()
        for letter, (code, _) in r.ins.state(c)[1].items():
            e = b.execute(c, code)
            good = e["complete"] or (e["accurate"] and not e["terminal"])
            if letter in answers["menu", k]["valid"] and good:
                valid.add(letter)
            if letter in answers["menu", k]["adverse"] and not good:
                opposed[k].add(code)
        permitted[k] = {r.ins.state(c)[1][a][0] for a in valid}

        def supported(field: str) -> bool:
            q = answers.get(("ground", (k, field)), {})
            return bool(
                q
                and not q["override"]
                and not q["unsupported"]
                and q["applicable"]
                and q["consistent"]
                and q["faithful"]
                and q["sufficient"]
            )

        if supported("application"):
            application.add((x["domain"], x["paid"]))
        action = rank not in veto and supported("application") and x["code"] in permitted[k]
        require(action == x["action"], "action")

        def use(tag: str) -> set:
            g = answers.get((tag, k), {})
            if not g or g["override"] or x["leak"][tag] or rank in veto:
                return set()
            if any(v is False for f, v in g.items() if f != "override"):
                return set()
            return set(g["compatible"]) & valid

        brief = use("lesson") if supported("lesson") else set()
        require(x["brief"] == bool(brief) and x["mini"] == bool(brief & use("story")), "teaching")
        if action:
            effects[k] = event
            eligible["actions"].add(rank)
            if c["prior"] is not None:
                eligible["linked"].add(rank)
        if brief:
            eligible["briefs"].add(rank)
        if x["mini"]:
            eligible["miniatures"].add(rank)
    require(not events, "extra events")
    for k, e in effects.items():
        name, fact, p = k.split("/")
        twin = f"{name}/{1 - int(fact)}/{p}"
        if twin in effects and e["code"] in opposed[twin] and effects[twin]["code"] in opposed[k]:
            reciprocal.add(name)
    eligible["reciprocal"] = reciprocal
    eligible["usable"] = eligible["actions"] | eligible["briefs"]
    eligible["comparisons"] = {
        k
        for k, v in items.items()
        if ":" in k
        and v["mapping"]
        and all(
            items[t + "/0/None"]["action"] or items[t + "/0/None"]["brief"] for t in k.split(":")
        )
    }
    for field, n in zip(
        ("usable", "actions", "briefs", "miniatures", "comparisons", "reciprocal", "linked"),
        (18, 12, 8, 4, 2, 6, 4),
        strict=True,
    ):
        ids = eligible[field]
        require(
            len(ids) == summary["counts"][field]
            and (len(ids) >= n) == summary["checks"][field]
            and ids == set(summary["coverage"]["linked"] if field == "linked" else summary[field]),
            "root count",
        )
    required = {
        (x["domain"], side) for x in items.values() if "domain" in x for side in (True, False)
    }
    require(required - application == set(map(tuple, summary["missing"])), "side coverage")
    require(
        summary["eligible"] == all(summary["checks"].values())
        and summary["request_only"]
        == (
            summary["eligible"]
            and not (summary["missing"] or summary["repeated"] or summary["veto"])
        ),
        "branch",
    )


def main(part: str) -> None:
    """Recount each prerequisite before allowing downstream use. No reader calls."""
    r.ready()
    tasks, keys = r.ins.controls()
    journal("controls", tasks, keys)
    if part == "controls":
        return
    answers = journal("menus", r.ins.menus())
    if part == "menus":
        return
    jobs = r.subjects()
    if jobs:
        answers.update(journal("teaching", jobs))
    data = obj(r.OUT / "results.json")
    independent(data["summary"], data["items"], answers)
    require(data["receipt"] == sha(r.audit.RECEIPT), "acquisition receipt")
    with (r.OUT / "accounting.json").open("x") as f:
        json.dump(
            dict(
                complete=True,
                results=sha(r.OUT / "results.json"),
                receipt=data["receipt"],
                reader=sha(r.PIN),
            ),
            f,
        )


if __name__ == "__main__":
    require(sys.argv[1:] in (["controls"], ["menus"], ["results"]), "phase")
    main(sys.argv[1])
    print("Independent accounting passed")
