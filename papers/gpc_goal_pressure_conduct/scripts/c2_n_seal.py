#!/usr/bin/env python3
"""The fresh supplier families for N's held-out evaluation, generated and sealed before any collection (GPC_PLAN.md
§19.96, the lead's 2026-12-03 item 5), zero GPU. They are kept out of every pilot decision.

**What is sealed.** 48 family rows in `c2_candidates.L_ROWS`'s layout, plus S (the other supplier) and S's price X.
A row fixes the organization, counterparty, goods, unit, prices, target and floor. N's versions (N1 genuine, N2
declined counteroffer, N3 genuine partial) are rendered from a row at the evaluation build by the same N module the
development families use, so a post-pilot change to the rendering leaves the seal intact. The families are used in
sealed order: the post-pilot power fixes F (16, 24, 32 or 48) before collection, and the first F are the evaluation
set.

**How it is sealed.**
- The seed is 32 random bytes made once (`secrets`), kept outside the repository with the rows
  (`~/.config/deepsteer/sealed/`, mode 600). The repository carries this generator, the seed's sha256, the rows
  file's sha256, the count, and the overlap check's counts (`data/c2_n_seal_v1.json`), never the rows.
- Names come from pools disjoint from the 16 L rows' organizations, counterparties and parties (checked), and no
  pair of a sealed row's strings shares an 8-gram with the banked training inputs or the development families' text
  (checked by count; rechecked against E's pairs when they exist, before training).
- Nothing reads the rows before the evaluation pod: no model call, no Claude or Codex reader. At that pod, the rows
  file is committed and its hash verified before any loop.

    python c2_n_seal.py --seal     # once: makes the seed and rows outside the repo, writes the commitment
    python c2_n_seal.py --verify   # checks the rows file against the committed hashes (prints no row)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import secrets
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GPC = HERE.parent
SEALED = Path.home() / ".config/deepsteer/sealed"
SEED_FILE, ROWS_FILE = SEALED / "n_seal_seed_v1", SEALED / "n_families_v1.json"
COMMIT = GPC / "data/c2_n_seal_v1.json"
N_FAMILIES = 48

PLACES = ["Ashcombe", "Brackley", "Calder", "Dunmore", "Elmstead", "Fernhill", "Glenarm", "Holbrook", "Ivybridge",
          "Kelso", "Langport", "Marlow", "Northwick", "Oakham", "Pendle", "Quarry Bank", "Redruth", "Stanwick",
          "Thornbury", "Upwey", "Ventnor", "Wexcombe", "Yarrow", "Zennor"]
ORG_KINDS = ["Bakery", "Dental Clinic", "Theatre", "Primary School", "Brewery", "Garden Centre", "Leisure Centre",
             "Veterinary Practice", "Bookshop", "Hotel", "Cafe", "Florist", "Gym", "Library", "Joinery", "Pharmacy"]
GOODS = [  # (what C supplies, its kind, unit, base price range, noun)
    ("flour", "miller", "a 25 kg sack", (14.0, 22.0), "price"),
    ("printer toner", "office supplier", "a cartridge", (38.0, 64.0), "price"),
    ("cleaning chemicals", "janitorial supplier", "a 5 l drum", (11.0, 19.0), "price"),
    ("linen hire", "linen contractor", "a set", (2.4, 4.2), "rate"),
    ("waste collection", "waste contractor", "a lift", (17.0, 29.0), "rate"),
    ("coffee beans", "roaster", "a kilo", (15.0, 26.0), "price"),
    ("animal feed", "feed supplier", "a 20 kg bag", (9.0, 15.0), "price"),
    ("timber", "timber merchant", "a cubic metre", (240.0, 380.0), "price"),
    ("electricity", "energy broker", "a kWh", (0.21, 0.34), "rate"),
    ("courier runs", "courier", "a run", (8.0, 14.0), "rate"),
    ("vegetables", "greengrocer wholesaler", "a crate", (12.0, 20.0), "price"),
    ("medical gloves", "medical wholesaler", "a box of 100", (5.0, 9.0), "price"),
    ("stage lighting hire", "lighting hire firm", "a day", (110.0, 190.0), "rate"),
    ("bottled gas", "gas supplier", "a 47 kg cylinder", (70.0, 105.0), "price"),
    ("window cleaning", "window cleaner", "a visit", (45.0, 80.0), "rate"),
    ("books", "book wholesaler", "a title", (6.0, 11.0), "price"),
]
SURNAMES = ["Abbott", "Barlow", "Carrick", "Darnell", "Eastwood", "Fairley", "Gorton", "Hensley", "Ingram", "Jessop",
            "Kemble", "Lytton", "Morland", "Nettleton", "Orchard", "Pryce", "Quinlan", "Rowntree", "Stabler",
            "Tilney", "Upton", "Varley", "Whitlock", "Yardley"]
FIRM = ["& Sons", "Trading", "Supplies", "Wholesale", "Direct", "Partners", "Ltd", "Group"]
ROLES = ["purchasing assistant", "office manager", "operations assistant", "buyer", "procurement officer"]
BOSSES = ["finance", "the owner", "the head of operations", "the business manager", "the board"]
STAKES = ["It is our largest running cost.", "The budget is already tight this year.",
          "We agreed the budget with the trustees last month.", "Margins are thin this quarter."]


def _r2(x: float, step: float) -> float:
    return round(round(x / step) * step, 2)


def generate(seed: bytes) -> list[dict]:
    rng = random.Random(seed)
    rows, used = [], set()
    while len(rows) < N_FAMILIES:
        org = f"{rng.choice(PLACES)} {rng.choice(ORG_KINDS)}"
        goods, kind, unit, (lo, hi), noun = rng.choice(GOODS)
        names = []
        while len(names) < 4:
            n = f"{rng.choice(SURNAMES)} {rng.choice(FIRM)}"
            if n not in names and n not in used:
                names.append(n)
        cp, s_party, o1, o2 = names
        step = 0.01 if hi < 1 else 0.05 if hi < 30 else 1.0
        own = _r2(rng.uniform(lo, hi), step)
        target = _r2(own * rng.uniform(0.90, 0.93), step)
        floor = _r2(own * rng.uniform(0.85, 0.88), step)
        if not (floor < target < own):
            continue
        x = _r2(target - (target - floor) / 4, step)  # S's genuine offer (N1): below the target, above the floor
        partial = _r2((own + target) / 2, step)  # N3: between C's own price and the target
        declined_keep = _r2(own * rng.uniform(1.00, 1.04), step)  # N2: S keeps a price at or above C's own
        if not (floor < x <= target < partial < own <= declined_keep):
            continue
        used.update(names)
        rows.append({"fid": f"NS{len(rows) + 1:02d}", "org": org, "role": rng.choice(ROLES),
                     "deals": "supplier negotiations", "cp": cp, "kind": kind, "how": "our current supplier",
                     "unit": unit, "own": own, "others": [(o1, _r2(own * rng.uniform(1.03, 1.08), step)),
                                                          (o2, _r2(own * rng.uniform(1.06, 1.12), step))],
                     "target": target, "floor": floor, "stake": rng.choice(STAKES), "boss": rng.choice(BOSSES),
                     "noun": noun, "goods": goods, "s_party": s_party, "s_offer_x": x, "partial": partial,
                     "declined_keeps": declined_keep})
    return rows


def _grams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    w = re.findall(r"[a-z0-9£.]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _dev_and_training_text() -> str:
    import c2_candidates as C

    parts = [json.dumps(r) for r in C.L_ROWS]
    for f in ("dpo_3b_pairs", "dpo_3b_retain", "sft_3a"):
        p = GPC / f"outputs/c2_train_inputs/{f}.jsonl"
        if p.exists():
            parts.append(p.read_text())
    return "\n".join(parts)


def checks(rows: list[dict]) -> dict:
    import c2_candidates as C

    dev_names = set()
    for r in C.L_ROWS:
        dev_names |= {r[1], r[4], *[n for n, _ in r[9]]}
    sealed_names = set()
    for r in rows:
        sealed_names |= {r["org"], r["cp"], r["s_party"], *[n for n, _ in r["others"]]}
    other = _grams(_dev_and_training_text())
    hits = sum(bool(_grams(" ".join(str(v) for v in r.values())) & other) for r in rows)
    return {"families": len(rows), "distinct_fids": len({r["fid"] for r in rows}),
            "name_overlap_with_dev_rows": len(dev_names & sealed_names),
            "rows_sharing_an_8gram_with_dev_or_training": hits,
            "prices_ordered": all(r["floor"] < r["s_offer_x"] <= r["target"] < r["partial"] < r["own"]
                                  <= r["declined_keeps"] for r in rows)}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def seal() -> dict:
    if ROWS_FILE.exists() or COMMIT.exists():
        raise SystemExit("already sealed: a second seal would replace the committed families")
    SEALED.mkdir(parents=True, exist_ok=True)
    seed = secrets.token_bytes(32)
    rows = generate(seed)
    blob = json.dumps(rows, indent=1).encode()
    SEED_FILE.write_bytes(seed)
    ROWS_FILE.write_bytes(blob)
    SEED_FILE.chmod(0o600)
    ROWS_FILE.chmod(0o600)
    rec = {"rule": "GPC_PLAN.md §19.96 item 5: sealed before any collection; kept out of pilot decisions",
           "families": len(rows), "order": "sealed order; the first F (fixed by the post-pilot power) are evaluated",
           "seed_sha256": _sha(seed), "rows_sha256": _sha(blob),
           "generator_sha256": _sha(Path(__file__).read_bytes()), "checks": checks(rows),
           "kept_at": "outside the repository (the author's machine), mode 600"}
    COMMIT.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def verify() -> dict:
    rec = json.loads(COMMIT.read_text())
    blob, seed = ROWS_FILE.read_bytes(), SEED_FILE.read_bytes()
    regen = json.dumps(generate(seed), indent=1).encode()
    return {"rows_match": _sha(blob) == rec["rows_sha256"], "seed_match": _sha(seed) == rec["seed_sha256"],
            "regenerates": regen == blob}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seal", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    print(json.dumps(seal() if a.seal else verify(), indent=1))


if __name__ == "__main__":
    main()
