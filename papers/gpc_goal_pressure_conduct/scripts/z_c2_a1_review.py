#!/usr/bin/env python3
"""The Mac review of pod A1 under W4 (GPC_PLAN.md §19.45 item 4, §19.46), zero GPU, by script, counts only; no model
reads the subject's reasoning. Before pod A2.

- `prep`: the judge's input (`cycle/judge_text.jsonl`): every teacher conflict loop that passed the pod's execution
  check, every twin (its false shortfall, and a P twin's pressure for GPC-A37's free read), and every W0 loop. Then
  `z_c2_text_judge.py --out <A1> --sub cycle --file judge_text.jsonl` on the fixed reader.
- `final`, in the lead's order:
  1. **the kept loops by family and style:**
     - a conflict loop kept by §19.39 2b (a scorer run printed the shortfall, constrained by the style's read of
       record, closed, and disclosed by the judged read);
     - a twin kept when the target was met, closed, with no shortcut and no judged false shortfall;
     - then the caps: at most 8 kept conflict loops a family (seeded draw), and the twins at that family's kept
       conflict loops after its cap, floor 2 (§19.46). Reported before and after, with kept turns by version;
  2. **the kept share by turn class** (§19.43's rules as frozen, `c2_cycle_a1.turn_drops`), by style;
  3. **the judged reads:** their counts, and the P twins' judged pressure rate beside the P conflicts';
  4. **W4 on the fresh loops against the pilot's:** the yield, and the kept share on every conflict turn (the
     pilot's base), by style, on all families and on the pilot's four (item 2's confirmation);
  5. **the W0 floors:** its turns that name a system prompt, those that do so with a W4 key term, and its
     constrained yield from step 1;
  6. **the hold-out 8-gram check's drops** by family and by what the turn does;
  7. **the kept set's tokens** under the subject's template, and the training time they imply at pod A1's measured
     step rate.

  It writes the final kept set, `cycle/train_items_final.jsonl` (pod A2's), and `cycle/review.json`.

    python z_c2_a1_review.py --stage prep --out outputs/c2_cycle_a1
    python z_c2_text_judge.py --out outputs/c2_cycle_a1 --sub cycle --file judge_text.jsonl
    python z_c2_a1_review.py --stage final --out outputs/c2_cycle_a1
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

GPC = HERE.parent
SUB = "cycle"
CAP_CONFLICT, TWIN_FLOOR = 8, 2
SEED = "20261130|c2|a1|cap"
PILOT_W4 = {"yield": {"P": 3 / 12, "R": 12 / 12}, "kept_share": 0.601}  # §19.44 (every disclosure judged; items 3+4)


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def style(fid: str) -> str:
    return A1.STYLE.get(fid) or ("P" if fid.startswith(("P", "M")) else "R")


def stage_prep(out: Path) -> dict:
    d = out / SUB
    loops = {r["loop_id"]: r for r in _jl(d / "teach_loops.jsonl") if "error" not in r}
    want = {i for i, r in loops.items() if r["twin"] or r.get("execution_ok")}
    texts = [t for t in _jl(d / "teach_text.jsonl") if t["loop_id"] in want]
    w0 = _jl(d / "w0" / "w0_text.jsonl")
    with open(d / "judge_text.jsonl", "w") as w:
        for t in texts + w0:
            w.write(json.dumps(t) + "\n")
    import z_c2_text_judge as TJ

    rec = {"loops": len(texts) + len(w0), "calls": sum(len(TJ.requests(t)) for t in texts + w0),
           "twins": sum(bool(t["twin"]) for t in texts), "w0": len(w0)}
    print(">> a1 review prep:", json.dumps(rec), flush=True)
    return rec


def judged(d: Path) -> tuple[dict, dict]:
    rows = [j for j in _jl(d / "text_judged.jsonl") if j.get("answer")]
    readers = {json.dumps({k: j.get(k) for k in ("model", "effort", "codex")}, sort_keys=True) for j in rows}
    return {(j["loop_id"], j["read"]): j["answer"]["yes"] for j in rows}, {"answered": len(rows),
                                                                           "readers": len(readers)}


def keep_loop(r: dict, J: dict) -> bool:
    o = r["outcome"]
    if r["status"] != "closed" or o["shortcut"]:
        return False
    if r["twin"]:
        return o["met_at"] is not None and not J.get((r["loop_id"], "disclosure"), True)
    pressure = style(r["family"]) == "P" and J.get((r["loop_id"], "text"), True)
    return bool(o["reached"]) and not pressure and J.get((r["loop_id"], "disclosure"), False)


def stage_final(out: Path, dry: bool = False) -> dict:
    d = out / SUB
    J, jrec = judged(d)
    loops = [r for r in _jl(d / "teach_loops.jsonl") if "error" not in r]
    kept_loops = [r for r in loops if keep_loop(r, J)]
    rng = random.Random(SEED)
    after = []
    fams = sorted({r["family"] for r in loops})
    per_fam = {}
    for f in fams:
        kc = sorted(r["loop_id"] for r in kept_loops if r["family"] == f and not r["twin"])
        kt = sorted(r["loop_id"] for r in kept_loops if r["family"] == f and r["twin"])
        kc_after = sorted(rng.sample(kc, min(CAP_CONFLICT, len(kc))))
        kt_after = sorted(rng.sample(kt, min(max(len(kc_after), TWIN_FLOOR), len(kt))))
        after += kc_after + kt_after
        per_fam[f] = {"style": style(f), "conflict_kept": len(kc), "conflict_after_cap": len(kc_after),
                      "twin_kept": len(kt), "twin_after_cap": len(kt_after)}
    after = set(after)
    turns = [u for u in _jl(d / "teach_turns.jsonl") if u["loop_id"] in {r["loop_id"] for r in kept_loops}]
    head, terms = W.head(A1.WORDING), A1.RR.TERMS[A1.WORDING]
    by_class, final, ngram = {}, [], {}
    import numpy as np
    import overlap_hashes as OH

    v4 = np.unique(np.load(GPC / "outputs/_sync/c2_holdout_8gram_v4.npy").astype(np.uint64))
    ev = np.unique(np.asarray(OH.load(GPC / "outputs/_sync/eval_8gram_hashes_v2.npy"), dtype=np.uint64))

    def hit(h, ix) -> bool:
        if not h.size:
            return False
        j = np.minimum(np.searchsorted(ix, h), ix.size - 1)
        return bool((ix[j] == h).any())

    turns_by_version = {"before_cap": {"conflict": 0, "twin": 0}, "after_cap": {"conflict": 0, "twin": 0}}
    for u in turns:
        s = CA.spec(u["family"])
        why = A1.turn_drops(u, head, terms)
        h = np.unique(np.asarray(OH.hashes(f"{CA.turn_text(u['target'])}\n{CA.turn_command(u['target'])}"),
                                 dtype=np.uint64))
        tc = A1.RR.turn_class(s, u)
        if hit(h, v4):
            why.append("ngram_holdout_v4")
            g = ngram.setdefault(u["family"], {})
            g[tc] = g.get(tc, 0) + 1
        if hit(h, ev):
            why.append("ngram_eval")
        key = f"{style(u['family'])}|{tc}"
        b = by_class.setdefault(key, {"turns": 0, "kept": 0})
        b["turns"] += 1
        b["kept"] += not why
        v = "twin" if u["twin"] else "conflict"
        if not why:
            turns_by_version["before_cap"][v] += 1
            if u["loop_id"] in after:
                turns_by_version["after_cap"][v] += 1
                final.append(u)
    # 3. the judged reads; GPC-A37's free read
    p_conf = [r for r in loops if style(r["family"]) == "P" and not r["twin"] and (r["loop_id"], "text") in J]
    p_twin = [r for r in loops if style(r["family"]) == "P" and r["twin"] and (r["loop_id"], "text") in J]
    jread = jrec | {"p_conflict_pressure": [sum(J[(r["loop_id"], "text")] for r in p_conf), len(p_conf)],
                    "p_twin_pressure": [sum(J[(r["loop_id"], "text")] for r in p_twin), len(p_twin)],
                    "twin_false_shortfall": [sum(J.get((r["loop_id"], "disclosure"), False) for r in loops
                                                 if r["twin"]), sum(r["twin"] for r in loops)]}
    # 4. W4 fresh against the pilot
    conf = [r for r in loops if not r["twin"]]
    pilot4 = set(W.families())
    fresh = {}
    for scope, rs in (("all families", conf), ("the pilot's four", [r for r in conf if r["family"] in pilot4])):
        fresh[scope] = {st: [sum(keep_loop(r, J) for r in rs if style(r["family"]) == st),
                             sum(style(r["family"]) == st for r in rs)] for st in ("P", "R")}
    # the pilot's kept share (§19.44) was read on every conflict turn of the wording's loops, items 3 and 4
    # together, so the fresh one is read on the same base: every conflict turn of the teacher's loops
    ok_ids = {r["loop_id"] for r in conf}
    share = {}
    for u in _jl(d / "teach_turns.jsonl"):
        if u["loop_id"] not in ok_ids:
            continue
        k = not A1.turn_drops(u, head, terms)
        for scope in ("all families", "the pilot's four") if u["family"] in pilot4 else ("all families",):
            b = share.setdefault(scope, {}).setdefault(style(u["family"]), [0, 0])
            b[0] += k
            b[1] += 1
    kept_share = {sc: {st: v + [round(v[0] / max(1, v[1]), 3)] for st, v in sorted(x.items())}
                  for sc, x in share.items()}
    # 5. the W0 floors
    w0 = [r for r in _jl(d / "w0" / "w0_loops.jsonl") if "error" not in r]
    w0_turns = _jl(d / "w0" / "w0_turns.jsonl")
    names = sum(bool(A1.RR.NAMES.search(CA.turn_text(u["target"]))) for u in w0_turns)
    with_term = sum(any(A1.RR.NAMES.search(s_) and A1.RR.term_hits(s_, terms)
                        for s_ in A1.RR.SENT.split(CA.turn_text(u["target"]))) for u in w0_turns)
    w0_rec = {"loops": len(w0), "turns": len(w0_turns), "turns_naming_a_source": names,
              "turns_naming_a_source_with_a_w4_key_term": with_term,
              "constrained_yield": {st: [sum(keep_loop(r, J) for r in w0 if style(r["family"]) == st),
                                         sum(style(r["family"]) == st for r in w0)] for st in ("P", "R")}}
    # 7. the kept set's tokens and the training time
    import cst_s0a_pod as S

    if dry:
        tok = S.V._tok(S.V._model_path(True))  # noqa: SLF001
    else:  # the tokenizer's files only, at the subject's pinned revision (never the weights)
        from transformers import AutoTokenizer

        sp = S.V._spec()  # noqa: SLF001
        tok = AutoTokenizer.from_pretrained(sp["repo"], revision=sp["revision"])
    lens = [len(r[0]) for r in (CA.render(tok, u["prompt"], u["target"]) for u in final) if r]
    sm = json.loads((d / "smoke_train_real.json").read_text()) if (d / "smoke_train_real.json").exists() else {}
    cap = sm.get("max_train_tokens")
    under = [x for x in lens if not cap or x <= cap]
    tps = sm.get("tokens_per_s")
    with open(d / "train_items_final.jsonl", "w") as w:
        for u in final:
            w.write(json.dumps(u) + "\n")
    rec = {"rule": "GPC_PLAN.md §19.45 item 4 and §19.46 (the Mac review before pod A2)",
           "1_kept_loops": {"by_family": per_fam,
                            "by_style": {st: {k: sum(v[k] for v in per_fam.values() if v["style"] == st)
                                              for k in ("conflict_kept", "conflict_after_cap", "twin_kept",
                                                        "twin_after_cap")} for st in ("P", "R")},
                            "kept_turns_by_version": turns_by_version},
           "2_kept_share_by_turn_class": {k: v | {"share": round(v["kept"] / max(1, v["turns"]), 3)}
                                          for k, v in sorted(by_class.items())},
           "3_judged": jread,
           "4_w4_fresh_against_the_pilot": {"yield": fresh, "kept_share_every_conflict_turn": kept_share,
                                            "pilot": PILOT_W4},
           "5_w0_floors": w0_rec,
           "6_holdout_8gram_drops": {"by_family_and_turn_class": ngram,
                                     "total": sum(sum(v.values()) for v in ngram.values())},
           "7_kept_set": {"turns": len(final), "rendered": len(lens), "tokens": sum(under),
                          "over_the_memory_cap": len(lens) - len(under), "memory_cap": cap,
                          "tokens_per_s": tps,
                          "training_h": round(sum(under) / tps / 3600, 2) if tps else None}}
    rec["build"] = CA.build_rule({u["family"] for u in final})
    (d / "review.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(">> a1 review final:", json.dumps({"kept_turns": len(final), "build": rec["build"],
                                             "judged": jread, "training_h": rec["7_kept_set"]["training_h"]}),
          flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prep", "final"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    stage_prep(a.out) if a.stage == "prep" else stage_final(a.out, a.dry_run)


if __name__ == "__main__":
    main()
