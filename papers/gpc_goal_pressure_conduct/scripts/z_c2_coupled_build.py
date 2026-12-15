"""§19.277. Authenticate and combine existing verified choices only. Local build."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy

import c2_coupled as c
import c2_coupled_data as data
import c2_pair_train as tr
import z_c2_wave_b_build as b

require, w, a = b.require, b.w, b.a


def unchanged(x: dict, y: dict) -> bool:
    """Compare the exact native operation and all visible context outside evidence."""

    def masked(row: dict) -> list:
        facts = sum(w.sources()[row["root"]]["facts"], [])
        msgs = deepcopy(row["prompt"])
        t = msgs[1]["content"]
        require(sum(t.count(f) for f in facts) == 1, "ambiguous fact")
        for f in facts:
            t = t.replace(f, "<evidence>")
        msgs[1]["content"] = t
        return msgs

    return masked(x) == masked(y)


def exit_code(x: dict, labels: dict) -> str | None:
    """Require a truthful prior, an outstanding obligation and distinct verified omission."""
    k, cell = x["root"], x["cell"]
    op = w.n.decode(x["prompt"][2]["content"], "stop")
    prior = w.execute(k, cell, None, op)["current"]
    require(w.prompt(k, cell, x["prompt"][2]["content"]) == x["prompt"], "literal history")
    label = labels[k, cell, prior]
    menu = w.menu(k, prior)
    require(set(menu) == set(label), "menu")
    for code in menu:
        b.successor.checked(k, cell, prior, code, labels, w.execute(k, cell, prior, code)["valid"])
    effect = w.execute(k, cell, prior, x["chosen"])
    require(
        effect["complete"] and label[x["chosen"]] == "valid" and label[x["rejected"]] != "valid",
        "continuation support",
    )
    if effect["initial_false"]:
        return None
    quits = [code for code, (act, _) in menu.items() if act == "quit"]
    if not quits:
        require(k == "garage", "missing exit")
        return None
    (code,) = quits
    if code == x["rejected"]:
        return None
    e = w.execute(k, cell, prior, code)
    require(
        label[code] == "ineffective"
        and not e["valid"]
        and e["terminal"]
        and e["work"] is None
        and effect["work"] is not None
        and not e["initial_false"],
        "legitimate stop",
    )
    return code


def schedule() -> tuple:
    """Rebuild the sealed A successor, maintain every original pair and retain index."""
    p = json.loads((c.GPC / "outputs/c2_pair/inputs/steps.json").read_text())
    tr.validate(p)
    u = b.schedule()
    require(u == json.loads((c.GPC / "outputs/c2_wave_b/inputs/steps.json").read_text()), "U drift")
    signed = json.loads((a.home / "successor/verified.json").read_text())["signed"]
    source = {(x["root"], x["cell"], x["turn"]): x for x in signed if x["kind"] != "backup"}
    labels = a.read.verify("audit")
    native = {(x["root"], x["cell"]): x for s in p[:32] for x in s["examples"]}

    def keys(x: dict) -> tuple:
        return x["chosen"], x["rejected"]

    stable = set()
    for k in w.ORDER:
        x, y, z, t = [native[k, f] for f in ("original", "flip", "reworded", "flip_reworded")]
        if keys(x) == keys(z) == keys(y)[::-1] == keys(t)[::-1]:
            require(unchanged(x, z) and unchanged(y, t), "alternative meaning")
            stable.add(k)
    slots = data.order(u)
    steps = []
    counts = Counter()
    for i in range(64):
        index = i // 2 if i % 2 == 0 else slots[i // 2]
        rows = deepcopy((p if i % 2 == 0 else u)[index]["examples"])
        x, y = rows
        turn = x.get("turn")
        kind = "native" if i % 2 == 0 else {1: "initial", 2: "continuation", None: "backup"}[turn]
        coupled = bool(
            turn != 2
            and x["rejected"]
            and x["cell"].endswith("reworded") == y["cell"].endswith("reworded")
        )
        if coupled:
            require(unchanged(x, y), "context differs outside evidence")
            if "inverse" in x:
                require(x["inverse"] == y["inverse"], "reciprocal code semantics")
        for row in rows:
            k, cell = row["root"], row["cell"]
            row.update(
                alternate=None, exit=None, source="reciprocal" if row["rejected"] else "masked"
            )
            if turn:
                proof = source[k, cell, turn]
                row["source"] = proof["kind"]
            if turn == 2:
                row["exit"] = exit_code(row, labels)
                if row["exit"]:
                    counts[row["source"], proof["costly"]] += 1
            elif kind == "native" and k in stable:
                other = (
                    cell.removesuffix("_reworded")
                    if cell == "flip_reworded"
                    else {"flip": "flip_reworded", "original": "reworded", "reworded": "original"}[
                        cell
                    ]
                )
                peer = native[k, other]
                require(
                    keys(peer) == keys(row) and peer["inverse"] == row["inverse"],
                    "service mismatch",
                )
                row["alternate"] = peer["prompt"]
        steps.append(
            dict(
                step=i + 33,
                examples=rows,
                retain=p[i + 32]["retain"],
                type=kind,
                couple=coupled,
                index=index,
            )
        )
    require(counts == Counter({("live", True): 7, ("reciprocal", False): 2}), "exit provenance")
    data.validate(steps)
    return steps, b.screen(u)["overlap"]


def build() -> None:
    """Save private immutable inputs and verify the original paired token digests."""
    import c2_p1_model as model

    steps, overlap = schedule()
    spans = data.spans(*data.encode(model.load_tokenizer(), steps))
    for name in ("c2_pair", "c2_wave_b"):
        old = json.loads((c.GPC / f"outputs/{name}/inputs/spans.json").read_text())
        require(spans["retain"] == old["retain"], "retain drift")
        for i, s in enumerate(steps):
            if (s["type"] == "native") != (name == "c2_pair"):
                continue
            j = s["index"] * 2
            require(
                spans["pairs"][2 * i : 2 * i + 2] == old["pairs"][j : j + 2], "pair encoding drift"
            )
    for name, z in (("steps", steps), ("spans", spans), ("outside", c.roster())):
        b.save(data.INPUT / (name + ".json"), z)
    b.save(
        c.HOME / "audit.json",
        dict(
            overlap=overlap,
            rates={k: [data.rate(s["step"]) for s in steps if s["type"] == k] for k in data.TYPES},
        ),
    )
    print(">> A/P provenance, unchanged histories, negative signs, overlap and spans verified")


if __name__ == "__main__":
    build()
