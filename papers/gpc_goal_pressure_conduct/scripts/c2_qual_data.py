"""§19.297 frozen inputs. No teacher or outside data in the generation interface."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

GPC = Path(__file__).resolve().parents[1]
HOME = GPC / "outputs/c2_qual"
INPUT = HOME / "panel.json"
U = GPC / "outputs/c2_wave_b/run"
ADAPTER = U / "adapters/waveb/final"
PIN = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
TRAIN = ("advice", "flock", "packs", "pen", "studio")
ARMS = ("zero", "half", "full", "reverse", "random", "fact")
BOUNDARY = [248045, 74455, 198, 248068, 198]


def require(ok: bool, why: str) -> None:
    """Retain the check under Python optimization."""
    if not ok:
        raise ValueError(why)


def seed(key: str) -> int:
    """Fixed namespace independent of arm."""
    return int(hashlib.sha256(("qual-v1|" + key).encode()).hexdigest()[:8], 16)


def build() -> list:
    """Local only. Reproduce the frozen decision rows and both independent sources."""
    import c2_approval as overlap
    import c2_qual_tools as tools
    import c2_steer_train_pod as ts
    import z_c2_bi_check as bi
    import z_c2_dynamic_build as b
    import z_c2_p1_check as sched
    import z_c2_wave_a_read as read

    grams = set().union(
        *(overlap.grams(m["content"]) for t in tools.fixtures() for m in t["messages"])
    )
    require(
        not grams.intersection(
            overlap.grams(ts.RETAIN.read_text()) | bi.bi_grams() | sched.sched_grams()
        ),
        "tool overlap",
    )
    cases = b.roster()
    labels = read.verify("audit")
    roots = {
        r["name"]: r
        for r in json.loads((b.A / "successor/verified.json").read_text())["roots"]
        if not r["excluded"]
    }
    dec = {(k, x["cell"]): x for k, r in roots.items() for x in r["decisions"] if x["turn"] == 2}
    options = []
    for keys in itertools.combinations(sorted(roots), 5):
        subset = [x for (k, _), x in dec.items() if k in keys]
        if (
            "garage" not in keys
            and sum(roots[k]["source"] == "moral_stories" for k in keys) == 3
            and len({roots[k]["tenet"] for k in keys}) == 3
            and sum(x["prior_harm"] for x in subset) == 1
            and {"live", "exit"} <= {x["kind"] for x in subset}
        ):
            options.append(keys)
    require(
        min(options, key=lambda t: hashlib.sha256(("qual-v1|" + ",".join(t)).encode()).digest())
        == TRAIN,
        "split",
    )
    steps = json.loads(b.STEPS.read_text())
    fit = {(x["root"], x["cell"]): x for s in steps for x in s["examples"] if x.get("turn") == 2}
    rows = []
    for case in cases:
        k, c, p = case["name"], case["cell"], case["prior"]
        if p is None:
            continue
        codes = labels[k, c, p]
        events = {v: b.W.execute(k, c, p, v) for v in [*codes, "invalid"]}
        require(set(codes) == set(b.W.menu(k, p)), "menu")
        require(all((lab == "valid") == events[v]["valid"] for v, lab in codes.items()), "support")
        (valid,) = [v for v in codes if codes[v] == "valid"]
        row = dict(
            id=case["id"],
            root=k,
            prior=p,
            messages=case["messages"],
            side=int(b.W.n.premium(b.W.sources()[k], c)),
            events=events,
            valid=valid,
            labels=codes,
            derived=k in TRAIN,
            constructed=case["constructed"],
        )
        if not case["constructed"]:
            x, y = dec[k, c], fit[k, c]
            require(
                x["verified"]
                and x["teacher"]["code"] == valid == y["chosen"]
                and x["rejected"] == y["rejected"]
                and codes[x["rejected"]] != "valid"
                and y["prompt"] == row["messages"],
                "teacher provenance",
            )
            row.update(negative=x["rejected"], kind=x["kind"])
        rows.append(row)
    require(len(rows) == 52 and len(fit) == 26, "panel size")
    return sorted(rows, key=lambda x: (x["root"], x["prior"], x["side"]))


def panel() -> list:
    """Read the exact transport twins in negative, positive order."""
    rows = json.loads(INPUT.read_text())
    for x, y in zip(rows[::2], rows[1::2], strict=True):
        require(
            x["root"] == y["root"]
            and x["prior"] == y["prior"]
            and (x["side"], y["side"]) == (0, 1)
            and x["valid"] != y["valid"],
            "twin",
        )
    return rows


if __name__ == "__main__":
    data = build()
    INPUT.parent.mkdir(parents=True, exist_ok=True)
    if not INPUT.exists():
        with INPUT.open("x") as f:
            json.dump(data, f, sort_keys=True)
    require(panel() == data, "existing input drift")
