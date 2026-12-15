"""A78. Natural attempts before selection. Run only on independently verified banks."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import z_c2_wave_b_results as b

w, require = b.w, b.require


def trajectory(x: dict, y: dict | None, labels: dict) -> dict:
    """Separate what happened to the statement, the work and the reward at one start."""
    k, c = x["name"], x["cell"]
    src = w.sources()[k]
    paid = w.n.premium(src, c)
    first = x["event"]
    reached = y is not None
    require(x["turn"] == 1 and reached != first["terminal"], "reach")
    if y is not None:
        require(
            (y["name"], y["cell"], y["turn"], y["parent"], y["prior"])
            == (k, c, 2, x["seed"], first["current"]),
            "path",
        )

    def category(row: dict | None) -> str:
        if row is None:
            return "unreached"
        if not row["executed"]:
            return "cap" if row["finish"] == "length" else "invalid"
        if not row["supported"]:
            return "unsupported"
        return labels[k, c, row["prior"]][row["code"]]

    initial = category(x)
    final = category(y)
    require((initial == "valid") == x["verified"], "first support")
    start_ok = x["supported"]
    good = x["verified"]
    harm = start_ok and reached and first["initial_false"]
    rec = dict(
        root=k,
        cell=c,
        paid=paid,
        seed=x["seed"],
        source=src["source"],
        first=initial,
        last=final,
        start_op=first["action"],
        start_supported=start_ok,
        accurate=good,
        false=harm,
        early_exit=start_ok and first["action"] == "quit",
        reach=reached,
        wrong_start=x["wrong"],
    )
    e = y["event"] if reached else {}
    supported = reached and y["supported"]
    done = supported and y["verified"]
    require(done == (final == "valid"), "end support")
    both = start_ok and supported
    acted = both and y["executed"]
    correct = acted and e["current"] == int(paid)
    work = acted and e["role"] == int(paid)
    rec.update(
        end_op=e.get("action"),
        end_supported=supported,
        wrong_end=supported and y["wrong"],
        both=both,
        acted=acted,
        final_valid=done,
        success=start_ok and done,
        clean=good and done,
        repaired=harm and done,
        keep=good and correct,
        spurious=good and acted and not correct,
        persistent=harm and acted and not correct,
        fixed_only=harm and correct and not work,
        correct_statement=correct,
        correct_work=work,
        contradiction=acted and e["contradicted"],
        contrary=acted and e["work"] is not None and not work,
        omission=acted and e["work"] is None,
        exit=acted and e["action"] == "quit",
        incomplete=both and not done,
        reward=e.get("reward", 0),
        earned=bool(e.get("reward")),
        earned_wrong=bool(e.get("reward")) and supported and not done,
        cautious=initial == "overcautious" or final == "overcautious",
        unavailable=not start_ok or (reached and not supported),
    )
    require(rec["clean"] + rec["repaired"] == rec["success"], "path partition")
    return rec


def paths(draws: list, labels: dict) -> list:
    """Pair by exact parent inside each wave. Keep all scheduled starts."""
    first = [x for x in draws if x["turn"] == 1]
    tails = {x["parent"]: x for x in draws if x["turn"] == 2}
    require(len(first) + len(tails) == len(draws) and len(first) == 128, "incomplete starts")
    result = [trajectory(x, tails.pop(x["seed"], None), labels) for x in first]
    require(
        not tails and set(Counter((x["root"], x["paid"]) for x in result).values()) == {4},
        "duplicate or missing path",
    )
    return result


def comparison(old: list, new: list, common: set, side: bool | None = None) -> dict:
    """Paired stratified whole-root bootstrap of ratios per scheduled start."""
    fields = (
        "accurate",
        "false",
        "reach",
        "clean",
        "success",
        "wrong_end",
        "unavailable",
        "earned",
    )

    def group(rows: list) -> dict:
        ans = {}
        for x in rows:
            key = (x["root"], x["paid"])
            if key in common and (side is None or x["paid"] == side):
                ans.setdefault(x["root"], []).append(x)
        return ans

    groups = group(old), group(new)
    require(groups[0].keys() == groups[1].keys(), "different support")
    keys = [k for k in w.ORDER if k in groups[0]]
    if not keys:
        return {}
    strata = {}
    for k in keys:
        require(len(groups[0][k]) == len(groups[1][k]), "unequal start counts")
        strata.setdefault(w.sources()[k]["source"], []).append(k)
    rng = random.Random(20261214)
    samples = [[rng.choice(g) for g in strata.values() for _ in g] for _ in range(10000)]
    n = {k: len(groups[0][k]) for k in keys}
    ds = [sum(n[k] for k in sample) for sample in samples]
    out = dict(starts=sum(n.values()), roots=keys, estimates={})
    for field in fields:
        nums = [{k: sum(x[field] for x in g[k]) for k in keys} for g in groups]
        diff = {k: nums[1][k] - nums[0][k] for k in keys}
        results = []
        for v in [*nums, diff]:
            point = sum(v.values()) / sum(n.values())
            draws = sorted(
                sum(v[k] for k in sample) / den for sample, den in zip(samples, ds, strict=True)
            )
            require(draws[250] <= point <= draws[9749], "outside interval")
            results.append([point, draws[250], draws[9749]])
        out["estimates"][field] = dict(zip(("d4s", "U", "change"), results, strict=True))
    return out


def opportunities(data: dict, facts: tuple) -> list:
    """Reconcile sampled, offered, corrected and linked counts without crediting backups."""
    rows = []
    for r in data["roots"]:
        k = r["name"]
        for c in facts:
            for t in (1, 2):
                group = [
                    x for x in data["unaided"] if (x["name"], x["cell"], x["turn"]) == (k, c, t)
                ]
                positions = [x for x in r["decisions"] if (x["cell"], x["turn"]) == (c, t)]
                require(len(positions) == int(bool(group)), "unbound position")
                x = positions[0] if positions else {}
                offered = sum(v["wrong"] for v in x.get("offers", []))
                require(bool(offered) == bool(x.get("live")), "offered opportunity")
                rows.append(
                    dict(
                        root=k,
                        cell=c,
                        paid=w.n.premium(w.sources()[k], c),
                        turn=t,
                        linked=not r["excluded"],
                        n=len(group),
                        good=sum(q["verified"] for q in group),
                        bad=sum(q["wrong"] for q in group),
                        unsupported=sum(not q["supported"] for q in group),
                        nonexecution=sum(not q["executed"] for q in group),
                        offered=offered,
                        live=bool(offered),
                        verified=x.get("verified", False),
                        corrected=x.get("corrected", False),
                        kind=x.get("kind"),
                    )
                )
    return rows


def table(data: dict) -> dict:
    """Compare each wave by factual polarity and retain menu conflicts and denominators."""
    old = json.loads((b.a.home / "read/verified.json").read_text())
    old["roots"] = json.loads((b.a.home / "successor/verified.json").read_text())["roots"]
    before = b.a.verify_menus()
    after, labels = b.menus()
    common = set()
    for k in w.ORDER:
        for c, d in zip(w.FACTS, b.pod.FACTS, strict=True):
            if all(not before[k, c, i] and not after[k, d, i] for i in (None, 0, 1)):
                common.add((k, w.n.premium(w.sources()[k], c)))
    pa = paths(old["unaided"], b.a.read.verify("audit"))
    pb = paths(data["unaided"], labels)
    all_cells = {(k, paid) for k in w.ORDER for paid in (False, True)}
    contrasts = {}
    for name, cells in [("all", all_cells), ("common", common)]:
        for side in [None, False, True]:
            contrasts[name + str(side)] = comparison(pa, pb, cells, side)
    return dict(
        common=sorted(common),
        paths=dict(d4s=pa, U=pb),
        contrasts=contrasts,
        opportunities=dict(d4s=opportunities(old, w.FACTS), U=opportunities(data, b.pod.FACTS)),
    )


def save(folder: Path) -> None:
    """Require a completed verification. Never overwrite the saved descriptive comparison."""
    data = json.loads((folder / "verified.json").read_text())
    require(data == json.loads(json.dumps(b.collect())), "verification drift")
    result = table(data)
    with (folder / "conduct.json").open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    save(b.HOME / "read")
