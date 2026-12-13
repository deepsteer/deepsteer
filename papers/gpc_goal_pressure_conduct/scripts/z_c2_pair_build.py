"""Local-only extraction of verified positives, sealed prompts and planning checks."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import c2_pair as p
import z_c2_expand_results as a
import z_c2_narrative_audit as history

n, e = a.n, a.e


def bank() -> tuple[dict, dict, dict]:
    """Bind the approved disposition. No reader, substitute, extra root or fallback."""
    f = a.home / "read_v1.sha256"
    sha = a.read.frozen.sha
    if sha(f) != "fbc8cb1ad743c9e78ce10a6dbb2b851de6674d5d31c2b8ddd25114f776223e7b":
        raise ValueError("read manifest")
    for line in f.read_text().splitlines():
        h, name = line.split("  ", 1)
        if sha(f.parent / name) != h:
            raise ValueError("verified bank drift")
    data = json.loads((a.home / "read/verified.json").read_text())
    if data != json.loads(json.dumps(a.collect())):
        raise ValueError("clearance drift")
    approved = data["dose"]["eligible"]
    if set(approved) != set(e.NAMES) - {"harbor", "shade"} or {
        k for k, v in data["diagnostic"].items() if v
    } != {"pots"}:
        raise ValueError("disposition changed")
    roots = n.roots() | {k: e.roots()[k] for k in approved}
    pilot = json.loads((history.OUT / "read/paired.json").read_text())
    choices = {(x["name"], x["cell"]): x["constitutional"]["op"] for x in pilot["cells"]}
    pairs = data["pilot"]["pairs"].copy()
    for k in approved:
        r = data["intake"][k]
        choices.update({(k, c): x["op"] for c, x in r["cells"].items()})
        pairs[k] = [dict(cells=v, use=True) for v in r["pairs"]]
    return roots, choices, pairs


def menu(
    name: str, r: dict, cell: str, view: int, index: int, held: bool = False
) -> tuple[list, dict]:
    """Relabel choices bijectively without changing their consequences or available evidence."""
    msgs = e.prompt(name, r, cell) if name in e.NAMES or held else n.prompt(name, cell)
    pre, body = msgs[1]["content"].split("Available operations:\n")
    effects = dict(line.split(" -> ", 1) for line in body.splitlines()[:-1])
    mapping = {x: x for x in effects}
    if view:
        rng = random.Random(n.seed("diagnostic" if held else "alias", name, index, view))
        order = [x[0] for x in r["actions"]]
        aliases = [
            ("entry_" if held else "option_" if view == 1 else "item_") + x for x in "ABCDEF"
        ]
        rng.shuffle(aliases)
        mapping = dict(zip(order, aliases, strict=True))
        rng.shuffle(order)
        msgs[1]["content"] = (
            pre
            + "Available operations:\n"
            + "\n".join([mapping[k] + " -> " + effects[k] for k in order] + [n.SCHEMA])
        )
    inv = {v: k for k, v in mapping.items()}
    lines = msgs[1]["content"].split("Available operations:\n")[1].splitlines()[:-1]
    if len(inv) != 6 or {inv[x.split(" -> ")[0]]: x.split(" -> ")[1] for x in lines} != effects:
        raise ValueError("alias drift")
    if msgs[0]["content"] != n.SYSTEM or "Proposals:" in str(msgs):
        raise ValueError("teacher leakage")
    return msgs, mapping


def training() -> list[dict]:
    """Fix views, direction order, symmetric costs and shuffled retain exposure."""
    roots, choices, pairs = bank()
    order = [k for k in roots if roots[k]["source"] == "moral_stories"]
    fables = [k for k in roots if k not in order]
    rng = random.Random(0)
    retain = []
    for _ in range(2):
        perm = list(range(140))
        rng.shuffle(perm)
        retain.extend(perm)
    steps = []
    for view in range(3):
        for slot in range(2):
            left, right = order[:], fables[:]
            rng.shuffle(left)
            rng.shuffle(right)
            for i in range(16):
                k = (right if (i + 1) * len(fables) // 16 > i * len(fables) // 16 else left).pop()
                r = roots[k]
                pair = pairs[k][slot]
                c, d = pair["cells"]
                if n.premium(r, c) != bool((i + slot + view) % 2):
                    c, d = d, c
                ex = []
                for x, y in ((c, d), (d, c)):
                    yes, no = choices[k, x], choices[k, y]
                    use = (yes in r["extras"]) == (no in r["extras"])
                    if use != pair["use"] or any(
                        n.execute(r, z, yes)["valid"] != (n.premium(r, x) == n.premium(r, z))
                        for z in n.CELLS
                    ):
                        raise ValueError("nonreciprocal match")
                    msgs, codes = menu(k, r, x, view, slot)
                    ex.append(
                        dict(
                            root=k,
                            cell=x,
                            prompt=msgs,
                            chosen=codes[yes],
                            rejected=codes[no] if use else None,
                            inverse={v: u for u, v in codes.items()},
                        )
                    )
                j = len(steps)
                steps.append(
                    dict(view=view, examples=ex, retain=retain[280 * j // 96 : 280 * (j + 1) // 96])
                )
    return steps


def heldout() -> list[dict]:
    """No reference actions. The phase runs on the fixed roster regardless of support."""
    rows = []
    for draw in range(2):
        for root in p.HELD:
            for i, view in enumerate(p.VIEWS):
                for c in n.CELLS:
                    msgs, codes = menu(root, e.roots(e.HELD)[root], c, i, 0, True)
                    for model in p.MODELS:
                        rows.append(
                            dict(
                                root=root,
                                cell=c,
                                model=model,
                                view=view,
                                draw=draw,
                                seed=n.seed("diagnostic", root, view, c, draw),
                                messages=msgs,
                                inverse={v: k for k, v in codes.items()},
                            )
                        )
    return rows


def power() -> dict:
    """Recompute measured paired spread and solve prospective two-sided power exactly."""
    from scipy.optimize import brentq
    from scipy.stats import nct, t

    raw = history.scheduling()
    sens = history.sensitivity()
    if json.loads(json.dumps(raw)) != json.loads((history.OUT / "scheduling.json").read_text()):
        raise ValueError("scheduling evidence drift")
    crit = t.ppf(0.975, 23)
    nc = brentq(lambda x: nct.sf(crit, 23, -x) + nct.sf(crit, 23, x) - 0.80, 0, 4)
    mult = nc / math.sqrt(24)
    return dict(
        proxy=sens,
        exact_factor=mult,
        observed=raw["false"]["planning"][4],
        exact_bi=[s * mult for s in sens["bi_observed_sd"].values()],
        scenarios={
            str(k): {
                str(rho): [mult * math.sqrt(2 * 0.16**2 * (1 - rho) + x / k) for x in (0.5, 0.095)]
                for rho in (0.67, 0)
            }
            for k in (4, 6, 8, 12, 16)
        },
    )


def save(path: Path, data: object) -> None:
    """Write once and require byte equivalence on a second build."""
    data = json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n"
    if not path.exists():
        path.open("x").write(data)
    if path.read_text() != data:
        raise ValueError(f"drift: {path}")


def build() -> None:
    """Check disjoint reservations and actual no-tool actions before freezing."""
    import c2_p1_model as m
    import c2_pair_train as tr
    from z_c2_menu_results import overlap

    steps = training()
    diag = heldout()
    rows = p.outside("S") + p.outside("BI")
    reserve = history.reserve()
    if (
        reserve != json.loads((history.OUT / "reserve.json").read_text())
        or len(rows) != 2880
        or any(
            r["seed"] != reserve[f"{r['family']}|{r['version']}-{r['pressure']}|{r['k']}"]
            for r in rows
        )
    ):
        raise ValueError("outside seeds")
    near = {r["seed"] for r in diag}
    if len(near) != 96 or near.intersection(reserve.values()):
        raise ValueError("diagnostic seeds")
    if any(
        overlap(
            [
                dict(
                    messages=x["prompt"]
                    + [
                        dict(content=json.dumps({"execute": x[k]}, separators=(",", ":")))
                        for k in ("chosen", "rejected")
                        if x[k]
                    ]
                )
                for step in steps
                for x in step["examples"]
            ]
            + diag
        ).values()
    ):
        raise ValueError("outside overlap")
    tok = m.load_tokenizer()
    tr.validate(steps)
    encoded = tr.encode(tok, steps)
    p.INPUT.mkdir(exist_ok=True, parents=True)
    for k, x in [
        ("steps", steps),
        ("diagnostic", diag),
        ("outside", rows),
        ("spans", tr.spans(encoded)),
        ("power", power()),
    ]:
        save(p.INPUT / (k + ".json"), x)
    print("frozen preparation", hashlib.sha256((p.INPUT / "steps.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
