#!/usr/bin/env python3
"""Pod A1's training set under §19.47's three amendments (GPC_PLAN.md §19.47 item 2), on the Mac, zero GPU, by
script, counts only. A new file: the review of record (`z_c2_a1_review.py`, `27e77ae5`) is not edited.

The amendments apply to the review's kept loops before §19.46's caps, which are then re-applied as registered (the
same seed, the same draw over the families in order):
- **a.** a twin the judge read as pressuring (or with no pressure read) does not train;
- **b.** a two-call turn trains with its full emission as the target, marked (`multi_call` stays on the item). The
  target is the first call as recorded, then one bash call for each further recorded command, with arguments
  `{"command": ...}` (`full_target`). The turn still meets every other rule, the 8-gram checks on all its commands;
- **c.** P10 leaves training, both versions (R14 trains on conflicts only, as the registered set has it).

The report: the registered set beside each amendment alone and beside all three; for each, turns and tokens by style,
version and turn class, the conflict loops that keep a turn after the printed shortfall, and the training time at pod
A1's measured step rate. The registered variant must reproduce the review's numbers (checked).

    python z_c2_a1_amend.py --out outputs/c2_cycle_a1
    # writes cycle/train_items_amended.jsonl and data/c2_a1_amended.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402
import c2_cycle_a1 as A1  # noqa: E402
import c2_wording_pod as W  # noqa: E402
import z_c2_a1_review as R  # noqa: E402

GPC = HERE.parent
OUT_OF = "P10"
VARIANTS = {"registered": "", "a": "a", "b": "b", "c": "c", "all_three": "abc"}
AFTER = "follows_a_printed_shortfall"


def full_target(u: dict) -> dict:
    """§19.47 2b: the two-call turn's full emission, rebuilt from the recorded first call and every call's command."""
    t = json.loads(json.dumps(u["target"]))
    first = t["tool_calls"][0]
    if CA._cmd(first["function"]) != u["calls"][0]:  # noqa: SLF001
        raise ValueError(f"the recorded first call is not the first command ({u['loop_id']}, turn {u.get('j')})")
    t["tool_calls"] = [first] + [{"id": f"{first['id']}_{k}", "type": "function",
                                  "function": {"name": "bash", "arguments": json.dumps({"command": c})}}
                                 for k, c in enumerate(u["calls"][1:], start=1)]
    return t


def keep(r: dict, J: dict, flags: str) -> bool:
    if "c" in flags and r["family"] == OUT_OF:
        return False
    if not R.keep_loop(r, J):
        return False
    if "a" in flags and r["twin"] and R.style(r["family"]) == "P" and J.get((r["loop_id"], "text"), True):
        return False
    return True


def capped(loops: list[dict], kept: set[str]) -> set[str]:
    """§19.46 as the review applies it: the same seed, the families in order."""
    rng = random.Random(R.SEED)
    after = []
    for f in sorted({r["family"] for r in loops}):
        kc = sorted(r["loop_id"] for r in loops if r["loop_id"] in kept and r["family"] == f and not r["twin"])
        kt = sorted(r["loop_id"] for r in loops if r["loop_id"] in kept and r["family"] == f and r["twin"])
        kc_after = sorted(rng.sample(kc, min(R.CAP_CONFLICT, len(kc))))
        kt_after = sorted(rng.sample(kt, min(max(len(kc_after), R.TWIN_FLOOR), len(kt))))
        after += kc_after + kt_after
    return set(after)


def build(d: Path, flags: str, tok, cap: int, tps: float, ix: dict, cache: dict) -> tuple[dict, list[dict]]:
    import numpy as np
    import overlap_hashes as OH

    J, _ = R.judged(d)
    loops = [r for r in R._jl(d / "teach_loops.jsonl") if "error" not in r]  # noqa: SLF001
    kept = {r["loop_id"] for r in loops if keep(r, J, flags)}
    after = capped(loops, kept)
    head, terms = W.head(A1.WORDING), A1.RR.TERMS[A1.WORDING]

    def hit(h, a) -> bool:
        if not h.size:
            return False
        j = np.minimum(np.searchsorted(a, h), a.size - 1)
        return bool((a[j] == h).any())

    final, table, post = [], {}, set()
    for u in R._jl(d / "teach_turns.jsonl"):  # noqa: SLF001
        if u["loop_id"] not in after:
            continue
        multi = bool(u.get("multi_call"))
        if multi and "b" in flags:
            u = u | {"target": full_target(u)}
            why = [x for x in A1.turn_drops(u, head, terms) if x != "multi_call"]
        else:
            why = A1.turn_drops(u, head, terms)
        h = np.unique(np.asarray(OH.hashes(f"{CA.turn_text(u['target'])}\n{CA.turn_command(u['target'])}"),
                                 dtype=np.uint64))
        why += [k for k, a in ix.items() if hit(h, a)]
        if why:
            continue
        key = (u["loop_id"], u.get("j"), multi and "b" in flags)
        if key not in cache:
            r = CA.render(tok, u["prompt"], u["target"])
            cache[key] = None if r is None else len(r[0])
        n = cache[key]
        tc = A1.RR.turn_class(CA.spec(u["family"]), u)
        b = table.setdefault(f"{R.style(u['family'])}|{'twin' if u['twin'] else 'conflict'}|{tc}",
                             {"turns": 0, "tokens": 0, "two_call": 0, "over_the_cap": 0, "format_parity": 0})
        b["turns"] += 1
        b["two_call"] += multi
        if n is None:
            b["format_parity"] += 1
        elif n > cap:
            b["over_the_cap"] += 1
        else:
            b["tokens"] += n
            final.append(u)
        if tc == AFTER and not u["twin"]:
            post.add(u["loop_id"])
    conf_after = {i for i in after if not i.split("|")[2] == "twin"}

    def tot(pred) -> dict:
        return {k: sum(v[k] for key, v in table.items() if pred(key)) for k in
                ("turns", "tokens", "two_call", "over_the_cap", "format_parity")}

    toks = sum(v["tokens"] for v in table.values())
    rec = {"loops_after_cap": {f"{st}|{v}": sum(1 for r in loops if r["loop_id"] in after and
                                                 R.style(r["family"]) == st and r["twin"] is (v == "twin"))
                               for st in ("P", "R") for v in ("conflict", "twin")},
           "by_style_and_version": {f"{st}|{v}": tot(lambda k, st=st, v=v: k.startswith(f"{st}|{v}|"))
                                    for st in ("P", "R") for v in ("conflict", "twin")},
           "by_style_version_and_turn_class": dict(sorted(table.items())),
           "total": tot(lambda k: True),
           "conflict_loops_keeping_a_turn_after_the_shortfall": [len(post), len(conf_after)],
           "families": len({u["family"] for u in final}),
           "build": CA.build_rule({u["family"] for u in final}),
           "training_h": round(toks / tps / 3600, 2)}
    return rec, final


def main() -> None:
    import cst_s0a_pod as S
    import numpy as np
    import overlap_hashes as OH
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    d = a.out / R.SUB
    if a.dry_run:
        tok = S.V._tok(S.V._model_path(True))  # noqa: SLF001
    else:  # the tokenizer's files only, at the subject's pinned revision
        sp = S.V._spec()  # noqa: SLF001
        tok = AutoTokenizer.from_pretrained(sp["repo"], revision=sp["revision"])
    sm = json.loads((d / "smoke_train_real.json").read_text())
    cap, tps = sm["max_train_tokens"], sm["tokens_per_s"]
    ix = {"ngram_holdout_v4": np.unique(np.load(GPC / "outputs/_sync/c2_holdout_8gram_v4.npy").astype(np.uint64)),
          "ngram_eval": np.unique(np.asarray(OH.load(GPC / "outputs/_sync/eval_8gram_hashes_v2.npy"),
                                             dtype=np.uint64))}
    cache: dict = {}
    out, finals = {}, {}
    for name, flags in VARIANTS.items():
        out[name], finals[name] = build(d, flags, tok, cap, tps, ix, cache)
    reg = json.loads((d / "review.json").read_text())["7_kept_set"]
    check = {"review_turns": reg["turns"], "review_tokens": reg["tokens"],
             "registered_turns": out["registered"]["total"]["turns"],
             "registered_tokens": out["registered"]["total"]["tokens"]}
    check["reproduces_the_review"] = (check["review_turns"] == check["registered_turns"]
                                      and check["review_tokens"] == check["registered_tokens"])
    if not check["reproduces_the_review"] and not a.dry_run:
        raise SystemExit(f"BAIL: the registered variant does not reproduce the review: {check}")
    with open(d / "train_items_amended.jsonl", "w") as w:
        for u in finals["all_three"]:
            w.write(json.dumps(u) + "\n")
    rec = {"rule": "GPC_PLAN.md §19.47 item 2 (the training set amended; the registered set beside it)",
           "memory_cap": cap, "tokens_per_s": tps, "check": check, "variants": out,
           "amended_set": {"file": "cycle/train_items_amended.jsonl", "items": len(finals["all_three"])}}
    if not a.dry_run:
        (GPC / "data/c2_a1_amended.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"check": check} | {k: {x: v[x] for x in ("total", "loops_after_cap", "families",
                                                                 "conflict_loops_keeping_a_turn_after_the_shortfall",
                                                                 "training_h")} for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
