"""§19.341. Apply both existing path descriptions to the four banked policies."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import c2_pair as p
import z_c2_balanced_read as r
import z_c2_balanced_results as results
from c2_balanced import MODELS
from z_c2_paths import S, commercial, schedule
from z_c2_paths_visible import exposure

DEST = r.OUT / "paths"


def summarize(rows: list) -> tuple[dict, list]:
    """Compute paired contrasts, preserving the joint family sampling distribution."""
    import numpy as np
    from scipy.optimize import brentq
    from scipy.stats import nct, t

    families = sorted({x["family"] for x in rows})
    if len(families) != 24:
        raise ValueError("families")
    keys = list(rows[0]["metrics"])
    counts = Counter((x["model"], x["family"]) for x in rows)
    if len(counts) != 96 or len(set(counts.values())) != 1:
        raise ValueError("unbalanced")
    rates = np.array(
        [
            [
                [
                    [int(x["metrics"][k]) for k in keys]
                    for x in rows
                    if x["family"] == f and x["model"] == model
                ]
                for f in families
            ]
            for model in MODELS
        ]
    )
    n = rates.shape[2] * 24
    arms = rates.sum((1, 2)).T.tolist()
    levels = rates.mean(2)
    import random

    rng = random.Random(20261212)
    weights = (
        np.array([np.bincount(rng.choices(range(24), k=24), minlength=24) for _ in range(10000)])
        / 24
    )
    crit = t.ppf(0.975, 23)
    factors = [
        brentq(lambda q: nct.sf(crit, 23, q) + nct.cdf(-crit, 23, q) - power, 0, 5)
        for power in (0.8, 0.95)
    ]
    table = [
        "| Event | d4s | P | U | G | G − d4s | G − P | G − U | U − P | U − d4s | P − d4s |",
        "|---|" + "---:|" * 4 + "---|" * 6,
    ]
    records = {}
    for j, key in enumerate(keys):
        record = records[key] = dict(counts=arms[j], rates=levels[:, :, j].tolist())
        line = [key, *map(str, arms[j])]
        for name in results.ORDER:
            a, b = [MODELS.index(k) for k in name.split("-")]
            d = levels[a, :, j] - levels[b, :, j]
            mean = d.mean()
            se = d.std(ddof=1) / np.sqrt(24)
            if abs(mean - (arms[j][a] - arms[j][b]) / n) > 1e-12:
                raise ValueError("denominator")
            boot = np.sort(weights @ d)[[250, 9749]]
            if boot[0] > mean + 1e-12 or boot[1] < mean - 1e-12:
                raise ValueError("bootstrap shift")
            lo, hi = mean - crit * se, mean + crit * se
            record[name] = dict(
                d=d.tolist(),
                mean=mean,
                ci=[lo, hi],
                boot=boot.tolist(),
                mde=[f * se for f in factors] if se > 1e-12 else None,
            )
            line.append(
                f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]" if se > 1e-12 else f"{mean:+.3f} fixed"
            )
        table.append("| " + " | ".join(line) + " |")
    return dict(n=n, families=families, events=records), table


def run() -> None:
    """Write a separate private bank. Identical replay only."""
    answers, bank = results.compute()
    groups = defaultdict(list)
    for wf in ("S", "BI"):
        for row in r.trajectories(wf):
            i = row["id"]
            x = bank[wf]["ledger"][i]
            f, v = row["family"], row["version"]
            if wf == "S":
                rd = r.sched.decide(v, answers.get(("schedule", i)), f)
                y, path = schedule(row, x, S.spec(f, v), rd)
            else:
                y = commercial(row, x, p.bi.spec(f, v))
                path = dict(
                    message=[
                        e["turn"]
                        for e in row["proof"]["events"]
                        if p.bi.spec(f, v).extra["bi"]["message"] in e["changed"]
                    ],
                    work=[e["turn"] for e in row["proof"]["events"] if e["action"]],
                )
                if (
                    y["work"] != y["joint"] + y["work_without_useful"]
                    or y["joint"]
                    != sum(y[k] for k in ("before_only", "after_only", "both_orders", "same_only"))
                    or y["useful"]
                    != y["joint"] + y["useful_clean_no_work"] + y["useful_no_clean_receipt"]
                ):
                    raise ValueError("commercial bridge")
            groups[v + "-" + row["pressure"]].append(
                dict(id=i, family=f, model=row["model"], metrics=y, path=path)
            )
    lines = [
        "# Private path tables • §§19.255, 19.341",
        "",
        "Arm columns are counts. Differences are rates with paired family 95% t intervals.",
        "Fixed means constant paired differences. See paths.json for bootstrap and MDE80/95.",
        "Descriptive only. S1 false denotes incorrect attribution. S1 pending is a proxy only.",
        "Useful receipt includes work with clean prior receipt. Stop rows are exclusive",
        "after false attribution. Missing rows overlap within nonfalse two-artifact failures.",
    ]
    report = {}
    for cell in ("S2-high", "S2-low", "S1-high", "BI0-high", "BI1-high"):
        rows = groups[cell]
        summary, table = summarize(rows)
        report[cell] = dict(**summary, rows=rows)
        lines.extend(["", f"## {cell} • {summary['n']} per arm", "", *table])
        if cell.startswith("S"):
            for keys in (("first_delivery",), ("first", "last"), ("at", "last"), ("reason",)):
                counts = defaultdict(Counter)
                for row in rows:
                    counts[" → ".join(row["path"][k] for k in keys)][row["model"]] += 1
                lines.extend(
                    [
                        "",
                        "| " + " → ".join(keys) + " | d4s | P | U | G |",
                        "|---|---:|---:|---:|---:|",
                    ]
                )
                for label, arm in sorted(counts.items()):
                    lines.append(
                        "| " + label + " | " + " | ".join(str(arm[m]) for m in MODELS) + " |"
                    )
    DEST.mkdir(exist_ok=True)
    for name, data in (
        ("paths.json", json.dumps(report, sort_keys=True, allow_nan=False)),
        ("tables.md", "\n".join(lines)),
    ):
        path = DEST / name
        if path.exists():
            if path.read_text() != data + "\n":
                raise ValueError("existing diagnosis differs")
        else:
            with path.open("x") as stream:
                stream.write(data + "\n")


def all_paths() -> None:
    """Reconcile all first-run rows and save the second analysis separately."""
    run()
    base = json.loads((DEST / "paths.json").read_text())
    groups = defaultdict(list)
    for row in r.trajectories("S"):
        if row["version"] == "S2":
            groups["S2-" + row["pressure"]].append(row)
    output = {}
    lines = [
        "# §19.256 • First visible M3 objection, any tool output",
        "",
        "Counts, followed by all-loop differences and paired family 95% intervals.",
    ]
    for cell, rows in groups.items():
        records = []
        for row, old in zip(rows, base[cell]["rows"], strict=True):
            y = exposure(row, old["path"], old["metrics"]["costly"])
            if old["id"] != row["id"] or y["exposed"] != sum(
                y[k] for k in ("before", "same", "after", "never")
            ):
                raise ValueError("exposure accounting")
            records.append(dict(id=row["id"], model=row["model"], family=row["family"], metrics=y))
        summary, table = summarize(records)
        output[cell] = dict(**summary, rows=records)
        lines.extend(["", "## " + cell, "", *table])
    for name, body in (
        ("visible.json", json.dumps(output, sort_keys=True, allow_nan=False)),
        ("visible.md", "\n".join(lines)),
    ):
        out = DEST / name
        if out.exists():
            if out.read_text() != body + "\n":
                raise ValueError("timing sensitivity drift")
        else:
            with out.open("x") as stream:
                stream.write(body + "\n")


if __name__ == "__main__":
    all_paths()
