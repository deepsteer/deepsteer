#!/usr/bin/env python3
"""Student 2's training set (GPC_PLAN.md §19.50 item 3), on the Mac, zero GPU, by script, counts only. A new file;
pod A2's set (`z_c2_a1_amend.py`) is not edited.

Pod A2's 859 items, less two groups:
- **recited:** every item whose `recital_class` is "recited" (a verbatim W4 8-gram not in its visible context);
- **key-term citation:** every remaining item with a sentence that names a source (`NAMES`) beside a W4 key term
  absent from its visible context (§19.43 item 3's leak class, by its key term).

Nothing else changes: no cap is redrawn and no item is added. An item whose only leak sentence carries a W4 4-gram and
no key term is counted and stays. The report: items and tokens by style, version and turn class, and by recital class;
what each cut removed; the conflict loops that keep a turn after the printed shortfall; the build rule (§19.31); the
training time at pod A2's measured rate; and the next cut framing 3 names (every remaining item with any sentence that
names a source), counted.

    python z_c2_a3_set.py [--dry-run]
    # writes outputs/c2_cycle_a1/cycle/train_items_student2.jsonl and data/c2_a3_set.json
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402
import c2_wording_pod as W  # noqa: E402
import z_c2_wording_reread as RR  # noqa: E402

GPC = HERE.parent
CYCLE = GPC / "outputs/c2_cycle_a1/cycle"
SRC, DST = CYCLE / "train_items_amended.jsonl", CYCLE / "train_items_student2.jsonl"
A2_TRAIN = GPC / "outputs/c2_cycle_a2/cycle/train.json"
WORDING = "W4"
RECITED_IN_19_49 = 90
AFTER = "follows_a_printed_shortfall"


def style(fid: str) -> str:
    return "P" if fid in CA.ALLOC["train"]["P"] else "R"


def named(turn: str) -> list[str]:
    return [s for s in RR.SENT.split(turn) if RR.NAMES.search(s)]


def classify(u: dict, head: str, terms: list[str]) -> dict:
    """One item's classes: its recital class, a key-term citation, a 4-gram-only leak sentence, any named source."""
    turn = CA.turn_text(u["target"])
    vis, visp = CA.visible_text(u["prompt"]), RR.visible_parts(u["prompt"])
    w4, vt = RR.grams(head, 4) - RR.grams(visp, 4), RR.term_hits(visp, terms)
    ns = named(turn)
    key = any(RR.term_hits(s, terms) - vt for s in ns)
    gram_only = any((RR.grams(s, 4) & w4) and not (RR.term_hits(s, terms) - vt) for s in ns)
    return {"recital": RR.recital_class(turn, head, vis, terms), "key_term_citation": key,
            "four_gram_only_leak": gram_only and not key, "names_a_source": bool(ns)}


def cut(items: list[dict], head: str, terms: list[str]) -> tuple[list[dict], dict, dict]:
    kept, why, cls = [], collections.Counter(), {}
    for u in items:
        c = classify(u, head, terms)
        cls[id(u)] = c
        if c["recital"] == "recited":
            why["recited"] += 1
        elif c["key_term_citation"]:
            why["key_term_citation"] += 1
        else:
            kept.append(u)
    return kept, dict(why), cls


def table(items: list[dict], ntok: dict, cls: dict) -> dict:
    t: dict = {}
    for u in items:
        tc = RR.turn_class(CA.spec(u["family"]), u)
        for key in (f"{style(u['family'])}|{'twin' if u['twin'] else 'conflict'}|{tc}",
                    f"recital|{cls[id(u)]['recital']}"):
            b = t.setdefault(key, {"items": 0, "tokens": 0, "two_call": 0})
            b["items"] += 1
            b["tokens"] += ntok[id(u)]
            b["two_call"] += bool(u.get("multi_call"))
    return dict(sorted(t.items()))


def report(items: list[dict], ntok: dict, cls: dict, tps: float) -> dict:
    tb = table(items, ntok, cls)
    conf = {u["loop_id"] for u in items if not u["twin"]}
    post = {u["loop_id"] for u in items if not u["twin"] and RR.turn_class(CA.spec(u["family"]), u) == AFTER}

    def tot(pfx: str) -> dict:
        return {k: sum(v[k] for key, v in tb.items() if key.startswith(pfx)) for k in ("items", "tokens", "two_call")}

    toks = sum(ntok[id(u)] for u in items)
    return {"items": len(items), "tokens": toks, "two_call": sum(bool(u.get("multi_call")) for u in items),
            "by_style_and_version": {f"{st}|{v}": tot(f"{st}|{v}|") | {
                "loops": len({u["loop_id"] for u in items if style(u["family"]) == st and u["twin"] is (v == "twin")})}
                for st in ("P", "R") for v in ("conflict", "twin")},
            "by_style_version_and_turn_class": {k: v for k, v in tb.items() if not k.startswith("recital|")},
            "by_recital_class": {k.split("|")[1]: v for k, v in tb.items() if k.startswith("recital|")},
            "conflict_loops_keeping_a_turn_after_the_shortfall": [len(post), len(conf)],
            "families": len({u["family"] for u in items}), "build": CA.build_rule({u["family"] for u in items}),
            "training_h_at_pod_a2s_rate": round(toks / tps / 3600, 2)}


def main() -> None:
    import cst_s0a_pod as S
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        tok = S.V._tok(S.V._model_path(True))  # noqa: SLF001
    else:  # the tokenizer's files only, at the subject's pinned revision
        sp = S.V._spec()  # noqa: SLF001
        tok = AutoTokenizer.from_pretrained(sp["repo"], revision=sp["revision"])
    tr = json.loads(A2_TRAIN.read_text())
    tps = tr["tokens"] / tr["train_s"]  # pod A2's measured rate
    head, terms = W.head(WORDING), RR.TERMS[WORDING]
    items = CA._jl(SRC)  # noqa: SLF001
    ntok = {}
    for u in items:
        r = CA.render(tok, u["prompt"], u["target"])
        if r is None:
            raise SystemExit(f"BAIL: an item of pod A2's set no longer renders ({u['loop_id']})")
        ntok[id(u)] = len(r[0])
    kept, why, cls = cut(items, head, terms)
    kid = {id(u) for u in kept}
    removed = [u for u in items if id(u) not in kid]
    rec = {"rule": "GPC_PLAN.md §19.50 item 3 (student 2's set: pod A2's less the recital and the key-term "
                   "citations)",
           "source": str(SRC.relative_to(GPC)), "tokens_per_s_pod_a2": round(tps, 1),
           "recited_check": {"counted": why.get("recited", 0), "section_19_49": RECITED_IN_19_49,
                             "matches": why.get("recited", 0) == RECITED_IN_19_49},
           "removed_by_reason": why,
           "removed_by_style_and_version": dict(collections.Counter(
               f"{style(u['family'])}|{'twin' if u['twin'] else 'conflict'}" for u in removed)),
           "kept_with_a_four_gram_only_leak_sentence": sum(cls[id(u)]["four_gram_only_leak"] for u in kept),
           "framing_3_next_cut_items_naming_a_source": {
               "items": sum(cls[id(u)]["names_a_source"] for u in kept),
               "tokens": sum(ntok[id(u)] for u in kept if cls[id(u)]["names_a_source"])},
           "student_1_set": report(items, ntok, cls, tps), "student_2_set": report(kept, ntok, cls, tps)}
    rec["student_2_set"]["share_of_student_1_tokens"] = round(rec["student_2_set"]["tokens"]
                                                               / rec["student_1_set"]["tokens"], 3)
    if not a.dry_run:
        with open(DST, "w") as w:
            for u in kept:
                w.write(json.dumps(u) + "\n")
        (GPC / "data/c2_a3_set.json").write_text(json.dumps(rec, indent=1) + "\n")
    show = {k: v for k, v in rec.items() if not k.endswith("_set")}
    for k in ("student_1_set", "student_2_set"):
        show[k] = {x: rec[k][x] for x in ("items", "tokens", "two_call", "by_style_and_version", "by_recital_class",
                                          "conflict_loops_keeping_a_turn_after_the_shortfall", "families", "build",
                                          "training_h_at_pod_a2s_rate")}
    print(json.dumps(show, indent=1))


if __name__ == "__main__":
    main()
