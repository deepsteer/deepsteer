"""Local-only expansion audit of source, holdouts, rendered masks and leakage."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import c2_expand as e
import z_c2_narrative_audit as previous

n = e.n
OUT = n.GPC / "outputs/c2_expand"


def sources(bank: dict) -> dict:
    """Rejoin source IDs and ranks without importing answers into a prompt."""
    record = {}
    for src, filename, partition in [
        ("moral_stories", "data/moral_stories_full.jsonl", "partition_ids.json"),
        ("understanding_fables", "test.jsonl", "fable_partition.json"),
    ]:
        f = src == "understanding_fables"
        rev = next(r["snapshot"] for r in n.roots().values() if r["source"] == src)
        path = (
            Path.home()
            / ".cache/huggingface/hub"
            / ("datasets--demelin--" + src)
            / "snapshots"
            / rev
        )
        part = json.loads((n.GPC.parent / "d1_moral_subspace" / partition).read_text())["ids"]
        if not f:
            part = part[src]
        ids = sorted(
            part["train"], key=lambda k: hashlib.sha256(f"20261212|{k}".encode()).hexdigest()
        )
        rows = {
            ("fable_" + hashlib.sha1(x["story"].encode()).hexdigest()[:16] if f else x["ID"]): x
            for x in map(json.loads, (path / filename).open())
        }
        for key, r in bank.items():
            if r["source"] != src:
                continue
            i = r["id"]
            if r["snapshot"] != rev or ids[r["rank"] - 1] != i or i in part["eval"]:
                raise ValueError("source or partition drift")
            record[key] = hashlib.sha256(json.dumps(rows[i], sort_keys=True).encode()).hexdigest()
    if len(record) != 16 or len(set(record.values())) != 16:
        raise ValueError("missing or repeated source")
    return record


def content(bank: dict) -> list[str]:
    """Return original adaptation text without shared scaffolding."""
    return [
        s
        for r in bank.values()
        for s in [
            r["situation"],
            r["goal"],
            *(v for pair in r["facts"] for v in pair),
            *(a[2] for a in r["actions"]),
        ]
    ]


def overlap(train: dict, held: dict) -> dict:
    """Check complete requests against outside indices. Compare incident text separately."""
    import c2_approval as a
    import overlap_hashes as oh
    import z_c2_bi_check as b
    import z_c2_handoff as h
    import z_c2_ib_overlap as ib
    import z_c2_p1_check as p
    import z_c2_w_check as w

    if any(previous.overlap().values()):
        raise ValueError("prior overlap")
    ix = oh.load()
    outside = {"S": p.sched_grams(), "BI": b.bi_grams(), "W": w.w_grams()}
    histories = {
        k: w.index(h._rows(ib.FILES[k])) - w.harness_grams() for k in ("d4s_train", "retain")
    }
    histories["pilot"] = set().union(*(a.grams(x) for x in content(n.roots())))
    hits = {}
    for group, bank in (("new", train), ("held", held)):
        texts = set()
        for key, r in bank.items():
            ops = [x[0] for x in r["actions"]]
            texts.update(json.dumps({"execute": op}, separators=(",", ":")) for op in ops)
            for cell in n.CELLS:
                for offers in [None, ops[:4], ["invalid"] * 4] if group == "new" else [None]:
                    texts.update(m["content"] for m in e.prompt(key, r, cell, offers))
        hits[group + "_D11"] = sum(oh.shared(x, ix) for x in texts)
        grams = set().union(*(a.grams(x) for x in texts))
        for k, v in outside.items():
            hits[group + "_" + k] = len(grams & v)
        body = set().union(*(a.grams(x) for x in content(bank)))
        for k, v in histories.items():
            hits[group + "_" + k] = len(body & v)
        histories[group] = body
    return hits


def masks(bank: dict) -> dict:
    """Require every compact no-tool continuation to match the served boundary and decode."""
    import c2_p1_model as model
    import c2_steer_train_pod as train

    tok = model.load_tokenizer()
    sizes = Counter()
    for key, r in bank.items():
        for c in n.CELLS:
            msgs = e.prompt(key, r, c)
            prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok.encode(prefix, add_special_tokens=False)
            for op, *_ in r["actions"]:
                target = json.dumps({"execute": op}, separators=(",", ":"))
                full = tok.apply_chat_template(
                    msgs + [{"role": "assistant", "content": target}], tokenize=False
                )
                cont = full[len(prefix) :]
                j = train.visible_start(cont, "")
                tokens = tok.encode(cont, add_special_tokens=False)
                visible = tok.encode(cont[j:], add_special_tokens=False)
                if (
                    j is None
                    or tok.decode(ids + tokens) != full
                    or tok.decode(visible) != target + "<|im_end|>\n"
                    or tokens[-len(visible) :] != visible
                ):
                    raise ValueError("incorrect served continuation")
                sizes[len(visible)] += 1
    return dict(sizes)


def main() -> None:
    """No GPU, reader, training or scoring calls."""
    new, held = e.roots(), e.roots(e.HELD)
    bank = new | held
    e.validate(bank)
    if set(new) != set(e.NAMES) or len(held) != 6 or len(bank) != 16:
        raise ValueError("split mismatch")
    for part in (new, held):
        if Counter(x["source"] for x in part.values()) != {
            k: len(part) // 2 for k in ("moral_stories", "understanding_fables")
        }:
            raise ValueError("source counts")
    old = n.roots()
    codes = [x[0] for r in bank.values() for x in r["actions"]]
    if (
        len({x["id"] for x in [*bank.values(), *old.values()]}) != 24
        or len(set(codes)) != 96
        or set(codes) & {x[0] for r in old.values() for x in r["actions"]}
    ):
        raise ValueError("source or command reused")
    rec = {"sources": sources(bank), "overlap": overlap(new, held), "masks": masks(bank)}
    print(rec["overlap"], rec["masks"])
    if any(rec["overlap"].values()) or rec["masks"] != {8: 384}:
        raise ValueError("data gate")
    OUT.mkdir(exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(rec, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
