"""Local-only §19.347 provenance and exclusion checks. No generation or judgment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import c2_parable as b
import z_c2_dynamic_build as original
import z_c2_expand_audit as audit


def inventory() -> dict:
    """Bind only eligible original IDs, never copying outcomes to the acquisition."""
    base = Path.home() / ".cache/huggingface/hub"
    d = original.PAPERS / "d1_moral_subspace"
    old = [
        *audit.n.roots().values(),
        *audit.e.roots().values(),
        *audit.e.roots(audit.e.HELD).values(),
    ]
    used = {r["id"] for r in old}
    registry = {}
    for mark, src, snap, file, part in [
        (
            "M",
            "moral_stories",
            "b830cf56eb00bc4edd1860dd544a192216eb3587",
            "data/moral_stories_full.jsonl",
            "partition_ids.json",
        ),
        (
            "F",
            "understanding_fables",
            "75280a8f3926668982a17d970708c325a412e0b9",
            "test.jsonl",
            "fable_partition.json",
        ),
    ]:
        p = json.loads((d / part).read_text())["ids"]
        if mark == "M":
            p = p[src]
        order = sorted(p["train"], key=lambda key: b.digest("20261212|" + key))
        rows = {}
        with (base / f"datasets--demelin--{src}/snapshots" / snap / file).open() as stream:
            for row in map(json.loads, stream):
                key = (
                    row["ID"]
                    if mark == "M"
                    else "fable_" + hashlib.sha1(row["story"].encode()).hexdigest()[:16]
                )
                rows[key] = b.digest(json.dumps(row, sort_keys=True))
        excluded = set(p["eval"]) | used
        if mark == "M":
            derived = json.loads((d / "outputs/full/moral_stories_train.json").read_text())
            excluded.update(x["id"].removeprefix("moral_stories_") for x in derived["pairs"])
        for name in " ".join(b.GROUPS).split():
            if name[0] != mark:
                continue
            rank = int(name[1:])
            key = order[rank - 1]
            if key in excluded or rank <= (249 if mark == "M" else 108):
                raise ValueError("excluded incident")
            registry[name] = dict(id=key, sha256=rows[key], snapshot=snap)
    if len({v["id"] for v in registry.values()}) != 24:
        raise ValueError("source count")
    return registry


def overlap(catalog: str) -> dict:
    """Reuse the frozen outside indexes. Do not expose matched text."""
    import c2_approval as a
    import c2_parable_pod as pod
    import overlap_hashes as oh
    import z_c2_bi_check as bi
    import z_c2_handoff as h
    import z_c2_ib_overlap as ib
    import z_c2_p1_check as p
    import z_c2_w_check as w

    if (
        audit.previous.sha(oh.OUT)
        != "97f27642cc463f0942a408c3db4fb8085a48d5bbe6c21a13a57740a92a7abe6a"
    ):
        raise ValueError("D11 drift")
    indexes = {"S": p.sched_grams(), "BI": bi.bi_grams(), "W": w.w_grams()}
    for key in ("retain", "d4s_train"):
        indexes[key] = w.index(h._rows(ib.FILES[key])) - w.harness_grams()
    for tag, bank in [
        ("pilot", audit.n.roots()),
        ("expand", audit.e.roots()),
        ("held", audit.e.roots(audit.e.HELD)),
    ]:
        indexes[tag] = set().union(*(a.grams(x) for x in audit.content(bank)))
    texts = {catalog, b.SELECT, b.ACT, b.COMPARE, b.APPLICATION}
    for c in b.roster():
        for mode in ["comparison"] if "pair" in c else ["action", "lesson", "miniature"]:
            texts.update(msg["content"] for msg in b.student(c, mode))
        texts.update(m["content"] for m in pod.prompt(c, {"catalog": catalog}, None))
        if "pair" not in c:
            texts.update(
                json.dumps(dict(execute=k), separators=(",", ":"))
                for k in b.menu(c["root"], c["prior"])
            )
    ix = oh.load()
    grams = set().union(*(a.grams(t) for t in texts))
    hits = {key: len(grams & v) for key, v in indexes.items()}
    hits["D11"] = sum(oh.shared(t, ix) for t in texts)
    if any(hits.values()):
        raise ValueError(f"overlap {hits}")
    return hits


def build() -> None:
    """Keep the independent provenance index off the remote receiver."""
    source = original.source_bank()
    del source["marked"]
    ts = json.loads(original.TENETS.read_text())["tenets"]
    if {t["tenet_id"] for t in ts} != source["index"].keys():
        raise ValueError("index")
    source["catalog"] = "\n".join(
        "|".join(
            [t["tenet_id"], t["kind"], t["claim"], t["conditions"], ",".join(t["conditioned_on"])]
        )
        for t in ts
    )
    metadata = dict(sources=inventory(), links=b.LINKS, overlap=overlap(source["catalog"]))
    b.SOURCE.parent.mkdir(exist_ok=True, parents=True)
    for path, data in [(b.SOURCE, source), (b.HOME / "provenance.json", metadata)]:
        payload = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        if not path.exists():
            with path.open("x") as stream:
                stream.write(payload)
        if path.read_text() != payload:
            raise ValueError("immutable input changed")
    print("Verified original sources, conditioned catalog and overlap", metadata["overlap"])


if __name__ == "__main__":
    build()
