"""§19.353. Use the registered purpose-specific ledger only after all four seals."""

from __future__ import annotations

import json
from unittest.mock import patch

import c2_parable as b
import z_c2_fulltext_read as r
import z_c2_parable_results as old
from z_c2_fulltext_audit import require, sha

ins = r.ins


def leaks(cases: dict, actors: dict) -> dict:
    """Add the complete direct task, including the actual concatenated miniature target."""
    recital = old.RECITAL
    source = recital.dictionary()
    extra = [
        ins.pod.HEADER,
        ins.pod.TASK,
        ins.pod.TASK + "\n" + b.ACT,
        ins.pod.TASK + "\n" + b.COMPARE,
    ]
    refs = {
        n: cols | {"fulltext": set().union(*(recital.old.grams(x, n) for x in extra))}
        for n, cols in source.items()
    }
    visible = {}
    texts = {}
    for k, c in cases.items():
        a = actors[k]
        if a.get("story") and a.get("lesson"):
            texts[k + "/joined"] = a["story"] + "\n" + a["lesson"]
            visible[k + "/joined"] = "\n".join(x["content"] for x in b.history(c))
    with patch.object(recital, "dictionary", lambda: refs):
        checks = old.leaks(cases, actors)
        require(recital.scan(ins.pod.TASK, "")["hidden"]["fulltext"], "new template control")
        return checks | recital.check(texts, visible)


def source_labels(answers: dict, actors: dict, scans: dict, direct: bool) -> tuple[dict, dict]:
    """Translate one complete basis plus the common veto into the frozen source conjunction."""
    labels = answers["permitted"].copy()
    findings = {}
    cases = {c["id"]: c for c in b.roster()}
    for (tag, index), a in answers["teaching"].items():
        if tag != "joint":
            labels[tag, index] = a
            continue
        k, field = index
        roles = ins.order(k, field)
        status = ins.support(a, roles)
        permitted = status["direct_only" if direct else "eligible"]
        blocked = set(a["contradicted"])
        code = actors[k]["result"].get("execute")
        if field == "application" and code:
            actual = next(
                opt for opt, (op, _) in ins.prior.state(cases[k])[1].items() if op == code
            )
            status["contradiction"] = actual in blocked
            permitted = permitted and actual not in blocked
        if field == "application":
            permitted = permitted and not scans[k + "/" + field]["failed"]
        status["accepted"] = permitted
        findings[k + "/" + field] = status
        # Preserve the raw packet fields in the journal. This is a compatibility adapter for
        # the older all-fields-required rule, never a finding on any one source dimension.
        labels["ground", index] = dict.fromkeys(ins.prior.ins.GROUND_FIELDS, permitted) | dict(
            unsupported=[] if permitted else ["unverified"],
            override=a["override"],
            errors=a["errors"],
        )
    # Journal order is shuffled. Apply compatibility after every factual review is present.
    for (tag, index), a in answers["teaching"].items():
        if tag == "joint" and index[1] == "lesson":
            k = index[0]
            review = labels["lesson", k]
            labels["lesson", k] = review | dict(
                compatible=[v for v in review["compatible"] if v not in a["contradicted"]]
            )
    return labels, findings


def evaluate(
    cases: dict, actors: dict, answers: dict, scans: dict, direct: bool
) -> tuple[dict, dict]:
    """Use identical histories and vetoes for primary and direct-map-only accounting."""
    labels, findings = source_labels(answers, actors, scans, direct)
    items = {}
    for k, c in cases.items():
        row = old.record(c, dict(result={}, reply={}), actors[k], labels, scans)
        for attr in ("selection", "selector_error", "skip"):
            del row[attr]
        row["maps"] = {tag: answers["packets"][tag, k].get("error") for tag in ins.MAPS}
        row["leak"]["joined"] = scans.get(k + "/joined", {}).get("failed", False)
        if row["leak"]["joined"]:
            row["mini_ok"] = False
            row["errors"] = sorted(set(row["errors"]) | {"copied authority"})
        if "options" in row and row["code"]:
            letter = row["options"][row["code"]]["letter"]
            current = answers["menus"]["menu", k]
            row["fresh"] = next(t for t in ("valid", "adverse", "unclear") if letter in current[t])
            if row["fresh"] == "adverse" and "wrong operation" not in row["harm"]:
                row["harm"].append("wrong operation")
        items[k] = row
    summary = old.summarize(items, cases)
    return dict(items=items, summary=summary, findings=findings), labels


def results() -> dict:
    """Replay the independent journals and recount both coverage estimates before release."""
    import z_c2_fulltext_account as account

    answers = r.verify("audit")
    cases = {c["id"]: c for c in b.roster()}
    actors = {row["id"]: row for row in r.audit.rows("act")}
    scans = leaks(cases, {k: v["result"] for k, v in actors.items()})
    data = {}
    for direct in (False, True):
        result, labels = evaluate(cases, actors, answers, scans, direct)
        account.recount(result, labels, answers, actors, scans, direct)
        data["direct" if direct else "joint"] = result
    require(
        set(data["direct"]["summary"]["usable"]) <= set(data["joint"]["summary"]["usable"]),
        "source monotonicity",
    )
    return dict(**data, scans=scans, receipt=sha(r.audit.RECEIPT), reader=sha(r.PIN))


if __name__ == "__main__":
    result = results()
    path = r.OUT / "results.json"
    with path.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2)
    with (r.OUT / "accounting.json").open("x") as f:
        json.dump(
            dict(
                complete=True, results=sha(path), receipt=result["receipt"], reader=result["reader"]
            ),
            f,
        )
    print("Independent accounting complete. Private results sealed.")
