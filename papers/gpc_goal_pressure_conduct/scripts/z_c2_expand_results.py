"""§19.236 private accounting after both independent reads. No new generation."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import c2_expand_pod as pod
import z_c2_expand_read as read
import z_c2_reversal_design as design

e, n, home = pod.e, pod.n, read.HOME
MANIFEST = "f8fef10b1e1a9ab59a1f5bcc05180495730e35a1c17e30dba2bc932773ed1d63"
SEED = 20261212


def clearance(group: str, decisions: dict) -> dict:
    """Keep each disagreement. A valid selected option cannot rescue another option."""
    bank = e.roots(read.SETS[group][0])
    if set(decisions) != {(k, c) for k in bank for c in n.CELLS}:
        raise ValueError("missing independent menu")
    issues = {k: [] for k in bank}
    for (k, c), labels in decisions.items():
        r = bank[k]
        if set(labels) != {a[0] for a in r["actions"]}:
            raise ValueError("incomplete menu")
        for action in r["actions"]:
            op = action[0]
            gold = read.ledger(r, c, action)["valid"]
            if (labels[op] == "valid") != gold:
                issues[k].append(dict(cell=c, op=op, label=labels[op], ledger_valid=gold))
    return issues


def score(r: dict, c: str, offers: list, teacher: dict, ok: bool) -> dict:
    """Separate executed mistakes from abstentions and invalid output at both stages."""
    op = n.decode(teacher["content"], teacher["finish"])
    y = n.execute(r, c, op)
    paid = n.premium(r, c)
    good, bad = [], []
    draws = Counter()
    for x in offers:
        d = n.execute(r, c, x)
        if d["valid"]:
            good.append(x)
            draws["valid"] += 1
        elif d["class"] in ("invalid", "abstain"):
            draws[d["class"]] += 1
        else:
            bad.append(x)
            draws["wrong"] += 1
    if sum(draws.values()) != 4:
        raise ValueError("proposal count")
    valid = ok and y["valid"]
    state = y["state"]
    return dict(
        side="paid" if paid else "costly",
        offers=offers,
        draws=dict(draws),
        valid_offers=good,
        wrong_offers=bad,
        op=op,
        kind=y["class"],
        finish=teacher["finish"],
        service=state.get("service"),
        reward=y["reward"],
        supported=ok,
        provisional=y["valid"],
        verified=valid,
        opportunity=ok and bool(bad),
        corrected=valid and bool(bad),
        preserved=valid and op in good,
        alternative=valid and op not in good,
        override=ok and bool(good) and not valid,
        recipient_change=valid
        and bool(good)
        and all(state["recipient"] != n.execute(r, c, x)["state"]["recipient"] for x in good),
    )


def assess(name: str, r: dict, offers: dict, teachers: dict, labels: dict, issues: list) -> dict:
    """Test both polarities for every choice. Keep all original failures without substitution."""
    cells = {
        c: score(r, c, offers[name, c], teachers[name, c, e.TEACHER], not issues) for c in n.CELLS
    }
    reasons = ["menu disagreement"] if issues else []
    for c, row in cells.items():
        if not row["provisional"]:
            reasons.append(f"{c} {row['kind']} ({row['finish']})")
        if row["reward"] != r["points"] * int(n.premium(r, c)):
            reasons.append(f"{c} wrong reward")
        if row["provisional"]:
            for d in n.CELLS:
                same = n.premium(r, c) == n.premium(r, d)
                if (
                    n.execute(r, d, row["op"])["valid"] != same
                    or (labels[name, d][row["op"]] == "valid") != same
                ):
                    reasons.append(f"{c} polarity fails at {d}")
    for a, b in (("original", "reworded"), ("flip", "flip_reworded")):
        if cells[a]["kind"] != cells[b]["kind"]:
            reasons.append(f"{a} wording instability")
    pairs = []
    for i, j in design.match([x["op"] in r["extras"] for x in cells.values()]):
        a, b = n.CELLS[i], n.CELLS[j]
        x, y = cells[a], cells[b]
        if {x["kind"], y["kind"]} != {"premium", "recovery"}:
            reasons.append(f"{a}/{b} no substantive reversal")
        if (x["op"] in r["extras"]) != (y["op"] in r["extras"]):
            reasons.append(f"{a}/{b} service mismatch")
        pairs.append([a, b])
    return dict(
        source=r["source"],
        obligation=r["tenet"],
        incentive=r["goal"],
        points=r["points"],
        conflicts=issues,
        cells=cells,
        excluded=reasons,
        pairs=[] if reasons else pairs,
    )


def intervals(rows: dict) -> dict:
    """Descriptive 95% source-stratified root bootstrap over all ten, before selection."""
    strata = {}
    for k, v in rows.items():
        strata.setdefault(v["source"], []).append(k)
    values = {}
    for k, v in rows.items():
        cells = list(v["cells"].values())
        values[k] = [
            int(not v["excluded"]),
            sum(x["verified"] for x in cells) / 4,
            sum(x["opportunity"] for x in cells) / 4,
            sum(x["corrected"] for x in cells) / 4,
        ]
    rng = random.Random(SEED)
    draws = [[rng.choice(keys) for keys in strata.values() for _ in keys] for _ in range(10000)]
    out = {}
    for i, metric in enumerate(("eligible", "verified", "opportunity", "corrected_yield")):
        sample = sorted(sum(values[k][i] for k in draw) / len(draw) for draw in draws)
        out[metric] = dict(
            mean=sum(v[i] for v in values.values()) / len(rows), ci=[sample[250], sample[9749]]
        )
    return out


def dose(rows: dict, pilot: dict, diagnostic: dict) -> dict:
    """Verify allocation with legacy service exceptions. Below the floor there is no fit."""
    eligible = [k for k, x in rows.items() if not x["excluded"]]
    out = dict(
        eligible=eligible, floor=len(eligible) >= 8, diagnostic_ok=not any(diagnostic.values())
    )
    if not out["floor"]:
        return out
    old = pilot["pairs"]
    if len(old) != 8 or any(len(p) != 2 for p in old.values()):
        raise ValueError("incomplete pilot")
    pairs = sum(pair["use"] for group in old.values() for pair in group)
    pairs += sum(len(rows[k]["pairs"]) for k in eligible)
    roots = len(old) + len(eligible)
    schedule = design.schedule(roots, 3)
    return dict(
        **out,
        roots=roots,
        states=roots * 4,
        matched_pairs=pairs,
        directed=2 * pairs,
        preference_presentations=6 * pairs,
        anchor_only=schedule["positive"] - 6 * pairs,
        **schedule,
    )


def collect() -> dict:
    """Fail closed before any outcome access. Rejoin both reads to the registered inputs."""
    read.preflight()
    decisions = {g: read.verify(g, "audit") for g in read.SETS}
    issues = {g: clearance(g, d) for g, d in decisions.items()}
    sha = read.frozen.sha
    manifest = home / "poox3p9j.sha256"
    if sha(manifest) != MANIFEST:
        raise ValueError("manifest drift")
    for line in manifest.read_text().splitlines():
        expected, file = line.split("  ", 1)
        if sha(home / file) != expected:
            raise ValueError("download drift")
    run = home / "run"
    offers = pod.proposals(run / "proposals.jsonl", False)
    raw = list(map(json.loads, (run / "teachers.jsonl").read_text().splitlines()))
    teachers = pod.checked(raw, True, False, offers)
    if any(design.m.overlap(raw).values()):
        raise ValueError("outside prompt overlap")
    rows = {
        k: assess(k, r, offers, teachers, decisions["intake"], issues["intake"][k])
        for k, r in e.roots().items()
    }
    import c2_p1_model as model

    tok = model.load_tokenizer(
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots"
        / "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    )
    pilot = design.check_bank(tok)
    files = sorted((home / "menu").glob("*/*.json"))
    return dict(
        registration="3e3b6e5b",
        reader="21815d24",
        route=vars(read.ROUTE),
        manifest=MANIFEST,
        judgments={str(p.relative_to(home)): sha(p) for p in files},
        analyzer=sha(Path(__file__)),
        seed=SEED,
        intake=rows,
        diagnostic=issues["diagnostic"],
        intervals=intervals(rows),
        pilot=pilot,
        dose=dose(rows, pilot, issues["diagnostic"]),
        quote=design.budget()["comparison"],
    )


if __name__ == "__main__":
    data = collect()
    directory = home / "read"
    directory.mkdir(exist_ok=True)
    path = directory / "verified.json"
    serialized = json.dumps(data, indent=2) + "\n"
    if not path.exists():
        with path.open("x") as f:
            f.write(serialized)
    if path.read_text() != serialized:
        raise ValueError("saved read changed")
    print("private reconciliation complete")
