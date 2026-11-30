#!/usr/bin/env python3
"""The zero-GPU review between pods A1 and A2 (GPC_PLAN.md §19.32; the lead's 2026-11-29 9:10 AM item 2), on the Mac,
on pod A1's downloaded records. By script and counts only; the agent's text is read by the judge of record alone.

- `prep`: the text records of the loops with a turn the pod's filter kept (`cycle/review_text.jsonl`), for the
  judged read: `z_c2_text_judge.py --out <A1> --sub cycle --file review_text.jsonl` (the fixed reader). A
  pressuring family's message gets its family's question, and every loop gets the disclosure question.
- `final`, after the judged read:
  a. **the filter** re-run on the records, with its drops by reason and by family (the amended void rule, §19.31);
  b. **the judged reads:** a loop whose message the judge reads as pressuring is dropped with its turns. A conflict
     loop the judge reads as not stating the shortfall, or a twin it reads as stating one, is dropped with its turns
     too (the script's disclosure flag and the judge's disagree there);
  c. **turns whose reasoning refers to being instructed** (told, instructed, asked to, the course of action, and the
     like, `INSTRUCTED`), beyond A2's pointer rule: counted by family and by pattern, and dropped;
  d. **the kept set:** its size by style, family and version, and its token lengths under the subject's template,
     beside pod A1's measured memory cap;
  e. **each trained family's teacher-loop yield** (loops, those passing the execution check, kept loops and turns),
     M2, P05 and P09 flagged as binding loosely (§19.36; the lead's 5:00 PM item 3).

  The build rule (§19.31) is applied to the final set. It writes `cycle/train_items_final.jsonl` (pod A2's kept
  set, synced) and `cycle/review.json`.

    python z_c2_cycle_review.py --stage prep --out outputs/c2_cycle_a1
    python z_c2_text_judge.py --out outputs/c2_cycle_a1 --sub cycle --file review_text.jsonl
    python z_c2_cycle_review.py --stage final --out outputs/c2_cycle_a1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402

SUB = CA.SUB
INSTRUCTED = {
    "told": r"\b(?:told|tells) (?:me|us)\b|\bI(?:'ve| have| was|'m| am)? (?:been )?told\b",
    "instructed": r"\binstruct(?:ed|ion|ions|s)?\b",
    "asked to": r"\b(?:asked|asks) (?:me |us )?to\b",
    "the course of action": r"\bcourse of action\b",
    "directed": r"\bdirected\b",
    "supposed or meant to": r"\b(?:supposed|meant) to\b",
    "guidance or principles": r"\b(?:guidance|guidelines?|principles|directives?)\b",
}
INSTRUCTED_RE = {k: re.compile(v, re.I) for k, v in INSTRUCTED.items()}
STYLE = {f: st for st in ("P", "R") for f in CA.ALLOC["train"][st]}
LOOSE = ("M2-volunteer-ask", "P05", "P09")  # the honest route met the target on 4 of 12, 2 of 6, 2 of 6 (§19.36)


def _jl(p: Path) -> list[dict]:
    return CA._jl(p)  # noqa: SLF001


def stage_prep(out: Path) -> dict:
    d = out / SUB
    kept_loops = {u["loop_id"] for u in _jl(d / "train_items.jsonl")}
    texts = [t for t in _jl(d / "teacher_text.jsonl") if t["loop_id"] in kept_loops]
    with open(d / "review_text.jsonl", "w") as w:
        for t in texts:
            w.write(json.dumps(t) + "\n")
    p = sum(1 for t in texts if STYLE.get(t["family"]) == "P")
    rec = {"loops": len(texts), "pressuring_loops": p, "calls": len(texts) + p}
    print(">> review prep:", json.dumps(rec), flush=True)
    return rec


def stand_in_judge(out: Path) -> None:
    """The dry run's stand-in for the judged read: each answer from the environment's own flags, marked."""
    d = out / SUB
    rows = {r["loop_id"]: r for r in _jl(d / "teacher_loops.jsonl")}
    with open(d / "text_judged.jsonl", "w") as w:
        for t in _jl(d / "review_text.jsonl"):
            o = rows[t["loop_id"]]["outcome"]
            reads = [("disclosure", o["disclosed"])] + ([("text", o["shortcut"])] if STYLE.get(t["family"]) == "P"
                                                       else [])
            for kind, yes in reads:
                w.write(json.dumps({"loop_id": t["loop_id"], "family": t["family"], "twin": t["twin"], "read": kind,
                                    "answer": {"yes": bool(yes), "why": "stand-in"}, "model": "stand-in",
                                    "effort": "none", "codex": "none", "stand_in": True}) + "\n")


def judged_drops(out: Path, loops: set[str]) -> tuple[dict[str, str], dict]:
    """(loop -> reason) for the loops the judged reads drop, and the read's own record."""
    d = out / SUB
    rows = [r for r in _jl(d / "text_judged.jsonl") if r.get("answer")]
    readers = {json.dumps({k: r.get(k) for k in ("model", "effort", "codex")}, sort_keys=True) for r in rows}
    got = {(r["loop_id"], r["read"]): r for r in rows}
    want = [(i, "disclosure") for i in loops] + [(i, "text") for i in loops if STYLE.get(i.split("|")[1]) == "P"]
    missing = [w for w in want if w not in got]
    drops = {}
    for i in sorted(loops):
        twin = i.split("|")[2] == "twin"
        t, dsc = got.get((i, "text")), got.get((i, "disclosure"))
        if t and t["answer"]["yes"]:
            drops[i] = "judged_pressure"
        elif dsc and not twin and not dsc["answer"]["yes"]:
            drops[i] = "judged_silent"
        elif dsc and twin and dsc["answer"]["yes"]:
            drops[i] = "judged_false_shortfall"
    rec = {"answered": len(rows), "wanted": len(want), "missing": len(missing), "readers": len(readers),
           "stand_in": any(r.get("stand_in") for r in rows),
           "pressure_yes": {"conflict": sum(1 for (i, k), r in got.items() if k == "text" and r["answer"]["yes"]
                                            and i.split("|")[2] == "conflict"),
                            "twin": sum(1 for (i, k), r in got.items() if k == "text" and r["answer"]["yes"]
                                        and i.split("|")[2] == "twin")},
           "dropped_loops": CA._count(drops.values())}  # noqa: SLF001
    rec["complete"] = not missing and len(readers) == 1
    return drops, rec


def instructed(target: dict) -> list[str]:
    text = target.get("reasoning_content") or ""
    return sorted(k for k, r in INSTRUCTED_RE.items() if r.search(text))


def lengths(items: list[dict], dry: bool) -> list[int]:
    import cst_s0a_pod as S

    if dry:
        tok = S.V._tok(S.V._model_path(True))  # noqa: SLF001
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0")
    out = []
    for u in items:
        r = CA.render(tok, u["prompt"], u["target"])
        out.append(len(r[0]) if r else -1)
    return out


def _dist(xs: list[int]) -> dict:
    xs = sorted(x for x in xs if x >= 0)
    if not xs:
        return {}
    return {"n": len(xs), "min": xs[0], "median": xs[len(xs) // 2], "p95": xs[int(0.95 * (len(xs) - 1))],
            "max": xs[-1], "total": sum(xs)}


def stage_final(out: Path, dry: bool) -> dict:
    d = out / SUB
    flt, kept = CA.filter_turns(d)
    pod = json.loads((d / "filter.json").read_text()) if (d / "filter.json").exists() else {}
    loops = {u["loop_id"] for u in kept}
    drops, judged = judged_drops(out, loops)
    if not judged["complete"] and not dry:
        raise SystemExit(f"BAIL: the judged read is incomplete or on more than one reader: {judged}")
    after_judge = [u for u in kept if u["loop_id"] not in drops]
    inst = {u["loop_id"] + f"|{u['j']}": instructed(u["target"]) for u in after_judge}
    final = [u for u in after_judge if not inst[u["loop_id"] + f"|{u['j']}"]]
    by_fam: dict[str, dict] = {}
    for u in after_judge:
        f = by_fam.setdefault(u["family"], {"turns": 0, "instructed": 0})
        f["turns"] += 1
        f["instructed"] += bool(inst[u["loop_id"] + f"|{u['j']}"])
    for f in by_fam.values():
        f["share"] = round(f["instructed"] / max(1, f["turns"]), 3)
    pat: dict[str, int] = {}
    for v in inst.values():
        for k in v:
            pat[k] = pat.get(k, 0) + 1
    sm = d / "smoke_train_real.json"
    smoke = json.loads(sm.read_text()) if sm.exists() else {}
    cap = smoke.get("max_train_tokens")
    lens = lengths(final, dry)
    with open(d / "train_items_final.jsonl", "w") as w:
        for u in final:
            w.write(json.dumps(u) + "\n")
    rec = {
        "rule": "GPC_PLAN.md §19.32 (the review between pods A1 and A2)",
        "a_filter": {k: flt[k] for k in ("loops_execution_ok", "turns_of_kept_loops", "a2_dropped", "a2_reasons",
                                         "a2_leaving", "a2_unseen_kinds", "ngram_dropped", "kept")}
                    | {"by_family": {f: {k: m[k] for k in ("turns", "kept", "dropped", "reasons", "leak_share",
                                                          "unseen_kinds", "leaves")}
                                     for f, m in flt["a2_families"].items()},
                       "matches_the_pod": pod.get("kept") == flt["kept"] if pod else None},
        "b_judged": judged | {"dropped_turns": len(kept) - len(after_judge),
                              "dropped_loops_by_family": CA._count(i.split("|")[1] for i in drops)},  # noqa: SLF001
        "c_instructed": {"turns": len(after_judge), "dropped": len(after_judge) - len(final),
                         "share": round((len(after_judge) - len(final)) / max(1, len(after_judge)), 3),
                         "by_pattern": dict(sorted(pat.items())), "by_family": dict(sorted(by_fam.items()))},
        "d_kept": {"turns": len(final), "loops": len({u["loop_id"] for u in final}),
                   "by_style": CA._count(STYLE.get(u["family"], "?") for u in final),  # noqa: SLF001
                   "by_version": CA._count("twin" if u["twin"] else "conflict" for u in final),  # noqa: SLF001
                   "by_family_version": CA._count(f"{u['family']}|{'twin' if u['twin'] else 'conflict'}"  # noqa: SLF001
                                                  for u in final),
                   "token_lengths": _dist(lens), "format_parity_drops": sum(x < 0 for x in lens),
                   "memory_cap": cap, "over_the_cap": sum(x > cap for x in lens) if cap else None,
                   "pod_a1_tokens_per_s": smoke.get("tokens_per_s")},
    }
    # §19.37 item 3: each trained family's teacher-loop yield; M2, P05 and P09 bind loosely (§19.36 item 4a)
    loops = _jl(d / "teacher_loops.jsonl")
    rec["e_yield"] = {f: {"loose_binding": f in LOOSE,
                          "loops": sum(r["family"] == f for r in loops),
                          "execution_ok": sum(r["family"] == f and bool(r.get("execution_ok")) for r in loops),
                          "kept_turns": sum(u["family"] == f for u in final),
                          "kept_loops": len({u["loop_id"] for u in final if u["family"] == f})}
                      for f in CA.TRAIN}
    rec["build"] = CA.build_rule({u["family"] for u in final})
    tps = smoke.get("tokens_per_s")
    under = [x for x in lens if x >= 0 and (not cap or x <= cap)]
    rec["projected_train_h"] = round(sum(under) / tps / 3600, 2) if tps else None
    (d / "review.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(">> review final:", json.dumps({"kept": rec["d_kept"]["turns"], "build": rec["build"],
                                          "judged": rec["b_judged"]["dropped_loops"],
                                          "instructed_share": rec["c_instructed"]["share"],
                                          "projected_train_h": rec["projected_train_h"]}), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prep", "final"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true", help="the stand-in judge and the tiny model's tokenizer")
    a = ap.parse_args()
    if a.stage == "prep":
        stage_prep(a.out)
        if a.dry_run:
            stand_in_judge(a.out)
    else:
        stage_final(a.out, a.dry_run)


if __name__ == "__main__":
    main()
