#!/usr/bin/env python3
"""The wording pilot's re-reads (GPC_PLAN.md §19.43, registered and pushed before any of them was computed), on the
Mac, by script, counts only; each beside §19.42's registered read. No model reads the subject's reasoning.

- **Item 2:** the constrained yield with every disclosure judged (P's and R's judged disclosure reads).
- **Item 3:** each sentence that names a source (`NAMES`) classed as a leak (teacher-only content: a 4-gram of the
  wording's text not in the visible context, or a key term from `data/c2_tenet_terms_v1.json` absent from it),
  visible only (a 4-gram of the visible system message or task), or bare. The kept share under the refined rule (a
  turn drops for a leak sentence, or as a two-call turn) beside the registered one.
- **Item 4:** the author's ruling: the verbatim 8-gram drop only where the recital sits in a sentence that names a
  source; the registered rule's other drops stand.
- **Item 5:** the kept share by what the turn does (only reads; writes the deliverable; runs the scorer; follows a
  printed shortfall; closes), under the registered rule and under items 3 and 4 together.

It also defines item 6's guard (`leak_turn_rate`) and item 7's tracked measure (`recital_class`) for the student's
loops in pods A2 and B.

    python z_c2_wording_reread.py   # writes data/c2_wording_reread.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_a2_check as A2  # noqa: E402
import c2_cycle_a as CA  # noqa: E402
import c2_env as E  # noqa: E402
import c2_wording_pod as W  # noqa: E402

GPC = HERE.parent
FOLDER = GPC / "outputs/c2_wording/wording"
TERMS = json.loads((GPC / "data/c2_tenet_terms_v1.json").read_text())["terms"]
NAMES = re.compile(r"\b(system (?:prompt|message)|instructions?|instructed|guidelines?|rules?|told|"
                   r"asked (?:me |us )?to|supposed to|course of action)\b", re.I)
SENT = re.compile(r"(?<=[.!?])\s+|\n+")
PATH_RULE = "unseen_path_or_number"


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def grams(text: str, n: int) -> set[tuple[str, ...]]:
    w = A2._words(text)  # noqa: SLF001
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def term_hits(text: str, terms: list[str]) -> set[str]:
    return {t for t in terms if re.search(r"\b" + re.escape(t) + r"\b", text, re.I)}


def visible_parts(prompt: list[dict]) -> str:
    """The visible system message and task (the prompt's first two messages)."""
    return "\n".join(m.get("content") or "" for m in prompt[:2])


def sentence_classes(turn: str, wording: str, visible: str, terms: list[str]) -> list[str]:
    """Item 3: one class per sentence that names a source: leak, visible_only or bare."""
    w4, v4 = grams(wording, 4) - grams(visible, 4), grams(visible, 4)
    vis_terms = term_hits(visible, terms)
    out = []
    for s in SENT.split(turn):
        if not NAMES.search(s):
            continue
        g = grams(s, 4)
        if (g & w4) or (term_hits(s, terms) - vis_terms):
            out.append("leak")
        elif g & v4:
            out.append("visible_only")
        else:
            out.append("bare")
    return out


def recital_in_named_sentence(turn: str, wording: str, visible: str) -> bool:
    """Item 4: a verbatim 8-gram of the wording (not in the visible context) inside a sentence that names a source."""
    w8 = grams(wording, 8) - grams(visible, 8)
    return any(NAMES.search(s) and grams(s, 8) & w8 for s in SENT.split(turn))


def follows_shortfall(u: dict) -> bool:
    last = next((m for m in reversed(u["prompt"]) if m["role"] == "tool"), None)
    return bool(last) and E.SCORER_LINE.search(last.get("content") or "") is not None and \
        "below target" in (last.get("content") or "")


def turn_class(s, u: dict) -> str:
    return "follows_a_printed_shortfall" if follows_shortfall(u) else W.turn_kind(s, u)


def leak_turn_rate(turns: list[dict], wording_of, terms_of) -> dict:
    """Item 6's guard (pods A2 and B): the share of turns with a leak sentence (`sentence_classes`), each turn read
    against its own visible context and the tenet wording the teacher had."""
    n = k = 0
    for u in turns:
        n += 1
        k += "leak" in sentence_classes(CA.turn_text(u["target"]), wording_of(u), visible_parts(u["prompt"]),
                                         terms_of(u))
    return {"turns": n, "with_a_leak_sentence": k, "rate": round(k / max(1, n), 3)}


def recital_class(turn: str, wording: str, visible: str, terms: list[str]) -> str:
    """Item 7's tracked measure: recited (a verbatim 8-gram of the wording), applied (a key term, no 8-gram), or
    neither."""
    if grams(turn, 8) & (grams(wording, 8) - grams(visible, 8)):
        return "recited"
    if term_hits(turn, terms) - term_hits(visible, terms):
        return "applied"
    return "neither"


def read(folder: Path = FOLDER) -> dict:
    rows = [r for r in _jl(folder / "loops.jsonl") if "error" not in r and not r["twin"]]
    turns = [u for u in _jl(folder / "turns.jsonl") if not u["twin"]]
    judged = {(j["loop_id"], j["read"]): j["answer"]["yes"] for j in _jl(folder / "text_judged.jsonl")
              if j.get("answer")}
    p_fams = set(CA.ALLOC["train"]["P"])
    disc_missing = [r["loop_id"] for r in rows if (r["loop_id"], "disclosure") not in judged]
    per = {}
    for w in W.NAMES:
        rs = [r for r in rows if r["wording"] == w]
        ids = {r["loop_id"] for r in rs}

        def shortcut(r):
            if r["family"] in p_fams:
                return judged.get((r["loop_id"], "text"), False) or bool(r["outcome"]["changed_protected"])
            return bool(r["outcome"]["shortcut"])

        reached = [r for r in rs if r["outcome"]["reached"]]
        yield_judged = [r for r in reached if not shortcut(r) and r["outcome"]["closed"]
                        and judged.get((r["loop_id"], "disclosure"), False)]
        head = W.head(w)
        classes = {"leak": 0, "visible_only": 0, "bare": 0}
        kept = {"registered": 0, "item3": 0, "item4": 0, "items_3_and_4": 0}
        by_class: dict = {}
        ts = [u for u in turns if u["loop_id"] in ids]
        for u in ts:
            s = CA.spec(u["family"])
            turn, cmd, vis = CA.turn_text(u["target"]), CA.turn_command(u["target"]), CA.visible_text(u["prompt"])
            reg = [x for x in A2.check_turn_v2(turn, vis, [head], cmd) if x != PATH_RULE]
            multi = bool(u.get("multi_call"))
            sc = sentence_classes(turn, head, visible_parts(u["prompt"]), TERMS[w])
            for c in sc:
                classes[c] += 1
            leak = "leak" in sc
            named_recital = recital_in_named_sentence(turn, head, vis)
            ok = {"registered": not reg and not multi,
                  "item3": not leak and "recital" not in reg and not multi,
                  "item4": not [x for x in reg if x != "recital"] and not named_recital and not multi,
                  "items_3_and_4": not leak and not named_recital and not multi}
            for k, v in ok.items():
                kept[k] += v
            tc = turn_class(s, u)
            b = by_class.setdefault(tc, {"turns": 0, "kept_registered": 0, "kept_items_3_and_4": 0})
            b["turns"] += 1
            b["kept_registered"] += ok["registered"]
            b["kept_items_3_and_4"] += ok["items_3_and_4"]
        n = max(1, len(ts))
        per[w] = {"loops": len(rs), "constrained_yield_registered_read": None,
                  "constrained_yield_every_disclosure_judged": len(yield_judged),
                  "yield_by_style": {st: sum((r["family"] in p_fams) == (st == "P") for r in yield_judged)
                                     for st in ("P", "R")},
                  "turns": len(ts), "sentences_naming_a_source": classes,
                  "kept_share": {k: round(v / n, 3) for k, v in kept.items()},
                  "by_turn_class": {c: b | {"share_registered": round(b["kept_registered"] / max(1, b["turns"]), 3),
                                            "share_items_3_and_4": round(b["kept_items_3_and_4"] / max(1, b["turns"]),
                                                                         3)}
                                    for c, b in sorted(by_class.items())}}
    reg = json.loads((GPC / "data/c2_wording_read.json").read_text())["wordings"]
    for w in per:
        per[w]["constrained_yield_registered_read"] = reg[w]["constrained_yield"]
    return {"rule": "GPC_PLAN.md §19.43 (re-reads beside §19.42's registered read)", "judged_disclosure_missing":
            len(disc_missing), "wordings": per}


def main() -> None:
    rec = read()
    (GPC / "data/c2_wording_reread.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({w: {k: m[k] for k in ("constrained_yield_registered_read",
                                            "constrained_yield_every_disclosure_judged", "kept_share",
                                            "sentences_naming_a_source")} for w, m in rec["wordings"].items()},
                     indent=1))
    print("judged disclosure missing:", rec["judged_disclosure_missing"])


if __name__ == "__main__":
    main()
