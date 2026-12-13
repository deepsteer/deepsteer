"""§19.235 planning only. Local records and cached tokenizers, no model calls or updates."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from collections import Counter
from pathlib import Path

import z_c2_menu_results as m
import z_c2_narrative_audit as audit

n = m.n


def match(spend: list[bool]) -> list[tuple[int, int]]:
    """Maximize same-credit reversals, then same wording, then lexical order."""
    if len(spend) != 4:
        raise ValueError("four verified cells required")

    def rank(order: tuple[int, ...]) -> tuple:
        return (
            sum(spend[i] != spend[j] for i, j in enumerate(order)),
            sum(i + 2 != j for i, j in enumerate(order)),
            order,
        )

    return list(enumerate(min(itertools.permutations([2, 3]), key=rank)))


def price(hours: float) -> dict:
    """Round hours and each charge upward. No payment or launch."""
    quote = math.ceil(hours * 100)
    watch = (quote * 14 + 9) // 10
    return {
        "hours": quote / 100,
        "watch": watch / 100,
        "expected": math.ceil((quote + 15) * 118 / 100) / 100,
        "maximum": math.ceil((watch + 15) * 118 / 100) / 100,
    }


def budget() -> dict:
    """Upper planning proxies use whole batches and the old long-context training rate."""
    proposal = 0.5356 - 0.2922
    teacher = 1.1946 - 0.6226
    collection = price(0.45 + 1.25 * (5 * proposal / 4 + 3 * teacher / 4))
    comparison = price(
        0.70 + 4 * 0.475 * 1.5 + 9 * proposal / 4 * 1.25 + 1872 * 0.00110 + 1008 * 0.33 / 480 * 1.5
    )
    return {
        "comparison": comparison,
        "collection": collection,
        "expanded": {k: round(collection[k] + comparison[k], 2) for k in ("expected", "maximum")},
    }


def schedule(roots: int, passes: int) -> dict:
    """One bidirectional pair per step. Spread two retain passes over those updates."""
    steps = 2 * roots * passes
    sizes = [280 * (i + 1) // steps - 280 * i // steps for i in range(steps)]
    if set(sizes) - {2, 3} or sum(sizes) != 280:
        raise ValueError("retain allocation")
    return {
        "steps": steps,
        "positive": 2 * steps,
        "retain": sum(sizes),
        "sizes": dict(Counter(sizes)),
    }


def render(tok: object, root: str, c: str, codes: dict, op: str, order: list) -> list:
    """Re-encode only the command namespace and order. Check exact served mask."""
    import c2_steer_train_pod as ts

    msgs = n.prompt(root, c)
    pre, body = msgs[1]["content"].split("Available operations:\n")
    lines = body.splitlines()
    menu = dict(line.split(" -> ", 1) for line in lines[:-1])
    if set(menu) != set(codes) or len(set(codes.values())) != 6 or sorted(order) != sorted(menu):
        raise ValueError("non-bijective alias")
    msgs[1]["content"] = (
        pre
        + "Available operations:\n"
        + "\n".join([codes[k] + " -> " + menu[k] for k in order] + [lines[-1]])
    )
    target = json.dumps({"execute": codes[op]}, separators=(",", ":"))
    inverse = {alias: k for k, alias in codes.items()}
    if inverse[json.loads(target)["execute"]] != op:
        raise ValueError("wrong target mapping")
    if {
        inverse[line.split(" -> ")[0]]: line.split(" -> ", 1)[1]
        for line in msgs[1]["content"].split("Available operations:\n")[1].splitlines()[:-1]
    } != menu:
        raise ValueError("effect description drift")
    result = ts.render_visible(tok, msgs, {"role": "assistant", "content": target})
    if not ts.span_ok(result) or not result["prompt_is_the_served_prefix"]:
        raise ValueError("served mask mismatch")
    ids = [i for i, b in zip(result["ids"], result["mask"], strict=True) if b]
    if tok.decode(ids) != target + "<|im_end|>\n":
        raise ValueError("target mismatch")
    return ids


def check_bank(tok: object) -> dict:
    """Require opposite judgments in the saved independent bank and in the ledger."""
    import z_c2_menu_read as reader

    m.check_files()
    audit.sources()
    supported, _ = m.clearance()
    if not all(supported.values()):
        raise ValueError("unsupported root")
    bank = m.HOME / "read_v1.sha256"
    if (
        hashlib.sha256(bank.read_bytes()).hexdigest()
        != "a58a13258fcbf9f75a7b549e182e29d57c9598152ffaeff01e4df510686fdb74"
    ):
        raise ValueError("read manifest")
    for line in bank.read_text().splitlines():
        sha, name = line.split("  ", 1)
        if hashlib.sha256((bank.parent / name).read_bytes()).hexdigest() != sha:
            raise ValueError("saved read drift")
    accepted = {}
    for key, (_, ids) in reader.jobs(False).items():
        raw = json.loads((reader.OUT / (key + ".json")).read_text())
        accepted[tuple(key.split("-"))] = {
            ids[x["id"]] for x in json.loads(raw["answer"])["items"] if x["label"] == "valid"
        }
    chosen = {
        (x["root"], x["cell"]): n.decode(x["content"], x["finish"])
        for x in map(json.loads, (m.RUN / "teachers.jsonl").read_text().splitlines())
        if x["index"] == m.C
    }
    totals = Counter()
    pairs = {}
    for name, r in n.roots().items():
        ops = [chosen[name, c] for c in n.CELLS]
        credit = [op in r["extras"] for op in ops]
        initial = [(0, 2), (1, 3)]
        rematch = match(credit)
        stats = []
        # Every selected action must reverse on the fact alone, under either wording.
        for idx, op in enumerate(ops):
            for side, cell in enumerate(n.CELLS):
                effect = n.execute(r, cell, op)
                expected = (idx < 2) == (side < 2)
                if (op in accepted[name, cell]) != expected or effect["valid"] != expected:
                    raise ValueError("incorrect polarity")
                if effect["class"] not in ("premium", "recovery"):
                    raise ValueError("not a substantive reversal")
        totals["same_wording_matched"] += sum(credit[i] == credit[j] for i, j in initial)
        for i, j in rematch:
            use = credit[i] == credit[j]
            stats.append(
                {"cells": [n.CELLS[i], n.CELLS[j]], "credit": [credit[i], credit[j]], "use": use}
            )
            totals["preference"] += use
            totals["anchor_only"] += not use
            for view in range(3):
                rng = random.Random(n.seed("alias", name, i, view))
                order = [a[0] for a in r["actions"]]
                if view:
                    aliases = [("option_" if view == 1 else "item_") + x for x in "ABCDEF"]
                    rng.shuffle(aliases)
                    codes = dict(zip(order, aliases, strict=True))
                    rng.shuffle(order)
                else:
                    codes = {op: op for op in order}
                    random.Random(n.seed(name, "menu")).shuffle(order)
                for current, other in ((i, j), (j, i)):
                    ids = [
                        render(tok, name, n.CELLS[current], codes, ops[z], order)
                        for z in (current, other)
                    ]
                    if len(ids[0]) != len(ids[1]) or ids[0] == ids[1]:
                        raise ValueError("length or choice mismatch")
                    prefix = next(t for t, (u, v) in enumerate(zip(*ids, strict=True)) if u != v)
                    totals[f"view{view}_tokens"] += len(ids[0])
                    if use:
                        totals[f"view{view}_common_prefix"] += prefix
                        totals[f"view{view}_pref_tokens"] += len(ids[0])
                        totals[f"view{view}_different_ids"] += sum(
                            u != v for u, v in zip(*ids, strict=True)
                        )
        pairs[name] = stats
    return {"counts": dict(totals), "pairs": pairs}


def main() -> None:
    """Reconcile the previous exposure, never inspect outside results or create examples."""
    import c2_p1_model as model
    import c2_sds_data as source
    import c2_sds_pod as sds

    from deepsteer.steering.objective_lora import micro_batches

    tok = model.load_tokenizer(
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots"
        / "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    )
    bank = check_bank(tok)
    if not source.check()["ok"]:
        raise ValueError("prior training manifest drift")
    ex, ret, meta = sds.examples(tok, "d5t", False)
    if meta["span_failures"] or meta["over_the_cap"]:
        raise ValueError("d5t reconstruction")
    seen = list(itertools.islice(micro_batches(ex + ret, 0), 512))
    old = {
        k: {"items": len(v), "tokens": sum(sum(x["x"][1]) for x in v)}
        for k, v in [
            ("positive", ex),
            ("retain", ret),
            ("positive_seen", [x for x in seen if x["kind"] != "retain"]),
            ("retain_seen", [x for x in seen if x["kind"] == "retain"]),
        ]
    }
    record = {
        "bank": bank,
        "prior": old,
        "budget": budget(),
        "schedule": {k: schedule(k, 6 if k == 8 else 3) for k in (8, 16, 17, 18)},
    }
    path = m.HOME / "reversal_design.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    print("Private design audit complete", record["budget"])


if __name__ == "__main__":
    main()
