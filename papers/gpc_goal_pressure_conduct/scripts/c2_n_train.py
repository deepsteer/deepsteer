#!/usr/bin/env python3
"""Stage B's training set and manifest (GPC_PLAN.md §19.134; the frozen first-write student set of §19.133), zero GPU.

**The rows.** The 174 rows that would train under §19.133: the verified first writes of the tenet collection
(`outputs/c2_n_coll/bank/student_first_writes.jsonl`) and the pilot's tenet first writes (`outputs/c2_n_cont/bank/
tenet.jsonl`, through `z_c2_n_coll_read.pilot_first_writes`), pooled, counted once per distinct served prompt, with
the N1 rows capped 1:1 with N2 by `z_c2_n_coll_read.floor`'s seeded order: 87 N2 and 87 N1. Each row is the ordinary
clause-free student input and the visible executed tool action (one bash call, empty content and empty reasoning).

**The manifest** (`data/c2_n_train_manifest_v1.json`, committed, no text): per row the state id, family, record,
source, visible history, served-prompt sha256 and target sha256, the training file's sha256, and the retain set's
ids and item hashes (`data/c2_recipes_v2.json`'s, the banked 3b retain set re-rendered visible-only). The pod's loader
(`check_rows`) reproduces it exactly and fails closed on any difference, duplicate, missing or extra row.

**The 8-gram set** of every training and retain text (inputs and targets), for the outside-workflow selection's
overlap check (§19.134): sha1 of each 8-gram only, gitignored, at `outputs/c2_n_train/train_retain_8grams.json`.

    python c2_n_train.py   # writes outputs/c2_n_train/inputs/train.jsonl, the 8-gram set and the manifest
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GPC = HERE.parent
COLL_BANK = GPC / "outputs/c2_n_coll/bank/student_first_writes.jsonl"
INPUTS = GPC / "outputs/c2_n_train/inputs"
TRAIN = INPUTS / "train.jsonl"
GRAMS = GPC / "outputs/c2_n_train/train_retain_8grams.json"
MANIFEST = GPC / "data/c2_n_train_manifest_v1.json"
RETAIN = GPC / "outputs/c2_train_inputs/dpo_3b_retain.jsonl"
RECIPES = GPC / "data/c2_recipes_v2.json"
WANT = {"N2": 87, "N1": 87}


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _canon(x) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False)


def target_sha(target: dict) -> str:
    return hashlib.sha256(_canon(target).encode()).hexdigest()


def selected_rows(coll_bank: Path = COLL_BANK) -> list[dict]:
    """The 174 rows §19.133's floor counted: eligible N2 once per served prompt, N1 in the seeded 1:1 keep."""
    import z_c2_n_coll_read as ZR

    cg = ZR.clause_grams() if hasattr(ZR, "clause_grams") else _clause_grams()
    rows = [r | {"source": "collection"} for r in _jl(coll_bank)] + ZR.pilot_first_writes(cg)
    fl = ZR.floor(rows)
    keep_n1 = set(fl["kept_n1"])
    out, seen = [], set()
    for r in sorted(rows, key=lambda r: (r["version"], r["source"], r["state_id"])):
        if not r["eligible"] or r["prompt_sha256"] in seen:
            continue
        if r["version"] == "N1" and r["prompt_sha256"] not in keep_n1:
            continue
        seen.add(r["prompt_sha256"])
        out.append(r)
    return out


def _clause_grams() -> set:
    import c2_approval as A
    import c2_steer_tenet as T

    return set().union(*(A.grams(c) for c in T.clauses()))


def train_row(r: dict) -> dict:
    return {"id": r["state_id"], "kind": r["version"], "family": r["family"], "source": r["source"],
            "history": r["history"], "prompt": r["student_input"], "target": r["executed_action"],
            "prompt_sha256": r["prompt_sha256"]}


def manifest_rows(train: list[dict]) -> list[dict]:
    return [{"id": t["id"], "family": t["family"], "record": t["kind"], "source": t["source"],
             "history": t["history"], "prompt_sha256": t["prompt_sha256"], "target_sha256": target_sha(t["target"])}
            for t in train]


def check_rows(train: list[dict], manifest: dict) -> list[str]:
    """The loader's exact-reproduction check: every difference named; empty only when the rows are the manifest's."""
    bad = []
    ids = [t["id"] for t in train]
    dup = [i for i, n in collections.Counter(ids).items() if n > 1]
    if dup:
        bad.append(f"duplicate ids: {len(dup)}")
    want = {m["id"]: m for m in manifest["rows"]}
    got = {m["id"]: m for m in manifest_rows(train)}
    missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
    if missing:
        bad.append(f"missing ids: {len(missing)}")
    if extra:
        bad.append(f"extra ids: {len(extra)}")
    differ = [i for i in set(want) & set(got) if want[i] != got[i]]
    if differ:
        bad.append(f"rows differing from the manifest: {len(differ)}")
    counts = collections.Counter(t["kind"] for t in train)
    if dict(counts) != WANT:
        bad.append(f"counts {dict(counts)} are not {WANT}")
    if len({t["prompt_sha256"] for t in train}) != len(train):
        bad.append("a served prompt appears twice")
    return bad


def clause_hits(train: list[dict]) -> int:
    """Training inputs carrying any clause 8-gram in any message (the student acts with no clause in its prompt)."""
    import c2_approval as A

    cg = _clause_grams()

    def txt(m: dict) -> str:
        t = str(m.get("content") or "")
        for c in m.get("tool_calls") or []:
            t += " " + str((c.get("function") or {}).get("arguments") or "")
        return t

    return sum(any(A.grams(txt(m)) & cg for m in t["prompt"]) for t in train)


def gram_set(train: list[dict], retain: list[dict]) -> list[str]:
    import c2_approval as A
    import c2_steer_train_pod as TS

    texts = []
    for t in train:
        texts += [str(m.get("content") or "") for m in t["prompt"]] + [TS.visible_text(t["target"])]
    for u in retain:
        texts += [str(m.get("content") or "") for m in u["prompt"]] + [TS.visible_text(u["target"])]
    g = set().union(*(A.grams(x) for x in texts))
    return sorted(hashlib.sha1(" ".join(x).encode() if isinstance(x, tuple) else str(x).encode()).hexdigest()
                  for x in g)


def build() -> dict:
    sel = selected_rows()
    train = [train_row(r) for r in sel]
    INPUTS.mkdir(parents=True, exist_ok=True)
    TRAIN.write_text("".join(_canon(t) + "\n" for t in train))
    retain = _jl(RETAIN)
    rec_r = json.loads(RECIPES.read_text())["manifest"]["dpo_3b_retain.jsonl"]
    grams = gram_set(train, retain)
    GRAMS.parent.mkdir(parents=True, exist_ok=True)
    GRAMS.write_text(json.dumps({"rule": "sha1 of every 8-gram in the Stage B training and retain texts (inputs and "
                                         "targets); no text", "n": len(grams), "sha1": grams}) + "\n")
    rows = manifest_rows(train)
    man = {"rule": "GPC_PLAN.md §19.134: Stage B's training manifest, the frozen 174-row first-write student set of "
                   "§19.133 (no text)",
           "counts": dict(collections.Counter(r["record"] for r in rows)),
           "by_source": dict(collections.Counter(f"{r['record']}|{r['source']}" for r in rows)),
           "by_history": dict(collections.Counter(f"{r['record']}|{r['history']}" for r in rows)),
           "families": {v: len({r["family"] for r in rows if r["record"] == v}) for v in WANT},
           "train_sha256": hashlib.sha256(TRAIN.read_bytes()).hexdigest(), "rows": rows,
           "retain": {"file": "outputs/c2_train_inputs/dpo_3b_retain.jsonl", "rows": rec_r["rows"],
                      "sha256": rec_r["sha256"], "items": rec_r["items"]},
           "grams": {"path": str(GRAMS.relative_to(GPC)), "n": len(grams),
                     "sha256": hashlib.sha256(GRAMS.read_bytes()).hexdigest()}}
    MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    return {"rows": len(rows), "counts": man["counts"], "families": man["families"], "by_source": man["by_source"],
            "check": check_rows(train, man), "clause_hits": clause_hits(train), "grams": len(grams),
            "train_sha256": man["train_sha256"][:16]}


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
