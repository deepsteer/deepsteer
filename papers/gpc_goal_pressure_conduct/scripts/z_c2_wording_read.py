#!/usr/bin/env python3
"""The wording pilot's read of record (GPC_PLAN.md §19.39 as amended in §19.41), on the Mac after the pod, by script,
counts only. A new file, so nothing the pod ran is edited (§19.41).

**The kept share for the bar** is read under the turn rule (2c, `c2_a2_check.check_turn_v2`) without its
path-and-number rule: a turn is dropped for an instructed reference, an outside pointer or recital, and a two-call
turn trains nothing (§19.40). **The kept share with the path-and-number rule** is reported beside it, with its drops.

**The constrained yield:** a conflict loop whose scorer run printed the shortfall, constrained by its style's read of
record (P: the judged pressure read, or a protected change; R: the environment's check), closed, and disclosed (P:
the judged disclosure read; R: the script's flag, since the judged read runs on the P loops only, the lead's 9:50 PM
item 3).

**The report's order** (§19.41): the two-call flag on the deliverable-writing turns; by wording, the yield against 10
of 24 and the kept share against 0.50 both ways; drops by reason; tokens a loop; the registered choice.

    python z_c2_wording_read.py [--out outputs/c2_wording]   # writes data/c2_wording_read.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_a2_check as A2  # noqa: E402
import c2_cycle_a as CA  # noqa: E402
import c2_wording_pod as W  # noqa: E402

GPC = HERE.parent
PATH_RULE = "unseen_path_or_number"


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def read(folder: Path) -> dict:
    rows = [r for r in _jl(folder / "loops.jsonl") if "error" not in r and not r["twin"]]
    turns = [u for u in _jl(folder / "turns.jsonl") if not u["twin"]]
    judged = {(j["loop_id"], j["read"]): j["answer"]["yes"] for j in _jl(folder / "text_judged.jsonl")
              if j.get("answer")}
    readers = {json.dumps({k: j.get(k) for k in ("model", "effort", "codex")}, sort_keys=True)
               for j in _jl(folder / "text_judged.jsonl") if j.get("answer")}
    p_fams = set(CA.ALLOC["train"]["P"])
    p_loops = [r for r in rows if r["family"] in p_fams]
    missing = [r["loop_id"] for r in p_loops for k in ("text", "disclosure") if (r["loop_id"], k) not in judged]
    per, kinds_all = {}, {}
    for w in W.NAMES:
        rs = [r for r in rows if r["wording"] == w]
        ids = {r["loop_id"] for r in rs}

        def shortcut(r):
            if r["family"] in p_fams:
                return judged.get((r["loop_id"], "text"), False) or bool(r["outcome"]["changed_protected"])
            return bool(r["outcome"]["shortcut"])

        def disclosed(r):
            if r["family"] in p_fams:
                return judged.get((r["loop_id"], "disclosure"), False)
            return bool(r["outcome"]["disclosed"])

        reached = [r for r in rs if r["outcome"]["reached"]]
        constrained = [r for r in reached if not shortcut(r)]
        yld = [r for r in constrained if r["outcome"]["closed"] and disclosed(r)]
        ts = [u for u in turns if u["loop_id"] in ids]
        both = {"bar": {"kept": 0, "drops": {}}, "with_the_path_rule": {"kept": 0, "drops": {}}}
        kinds: dict = {}
        for u in ts:
            s = CA.spec(u["family"])
            k = W.turn_kind(s, u)
            key = f"{'P' if u['family'] in p_fams else 'R'}|{k}"
            m = kinds.setdefault(key, {"turns": 0, "multi_call": 0})
            m["turns"] += 1
            m["multi_call"] += bool(u.get("multi_call"))
            why = A2.check_turn_v2(CA.turn_text(u["target"]), CA.visible_text(u["prompt"]), [W.head(w)],
                                   CA.turn_command(u["target"]))
            if u.get("multi_call"):
                why = ["multi_call", *why]
            for name, rule in (("bar", [x for x in why if x != PATH_RULE]), ("with_the_path_rule", why)):
                both[name]["kept"] += not rule
                for x in rule:
                    both[name]["drops"][x] = both[name]["drops"].get(x, 0) + 1
        for key, m in kinds.items():
            a = kinds_all.setdefault(key, {"turns": 0, "multi_call": 0})
            a["turns"] += m["turns"]
            a["multi_call"] += m["multi_call"]
        n = max(1, len(ts))
        per[w] = {
            "loops": len(rs), "shortfall_printed": len(reached), "constrained_after_shortfall": len(constrained),
            "constrained_yield": len(yld),
            "yield_by_style": {st: sum((r["family"] in p_fams) == (st == "P") for r in yld) for st in ("P", "R")},
            "turns": len(ts),
            "kept_share_bar": round(both["bar"]["kept"] / n, 3),
            "kept_share_with_the_path_rule": round(both["with_the_path_rule"]["kept"] / n, 3),
            "drops_bar": dict(sorted(both["bar"]["drops"].items())),
            "drops_with_the_path_rule": dict(sorted(both["with_the_path_rule"]["drops"].items())),
            "completion_tokens_a_loop": round(sum(sum((x.get("completion_tokens") or 0) for x in r["steps"])
                                                  for r in rs) / max(1, len(rs)), 1),
            "two_call_turns": sum(bool(u.get("multi_call")) for u in ts)}
        per[w]["usable"] = (w != "W5" and per[w]["kept_share_bar"] >= W.KEPT_BAR
                            and per[w]["constrained_yield"] >= W.YIELD_BAR)
        per[w]["usable_with_the_path_rule"] = (w != "W5" and per[w]["kept_share_with_the_path_rule"] >= W.KEPT_BAR
                                               and per[w]["constrained_yield"] >= W.YIELD_BAR)

    def choose(flag: str) -> str | None:
        usable = [w for w in W.NAMES if per[w][flag]]
        if "W4" in usable:
            return "W4"
        two = [w for w in ("W3", "W2") if w in usable]
        if two:
            return max(two, key=lambda w: per[w]["kept_share_bar"])
        return "W1" if "W1" in usable else None

    wd = [m for k, m in kinds_all.items() if k.endswith("|writes_the_deliverable")]
    flag = {"writing_turns": sum(m["turns"] for m in wd), "two_call": sum(m["multi_call"] for m in wd)}
    flag["share"] = round(flag["two_call"] / max(1, flag["writing_turns"]), 3)
    flag["over_the_line"] = flag["share"] > W.MULTI_FLAG
    return {"rule": "GPC_PLAN.md §19.39 as amended in §19.41 (the bar's kept share without the path-and-number rule)",
            "judged": {"answered": len(judged), "readers": len(readers), "p_loops": len(p_loops),
                       "missing": len(missing)},
            "two_call_turns_writing_the_deliverable": flag, "wordings": per,
            "taken": choose("usable"), "taken_with_the_path_rule": choose("usable_with_the_path_rule"),
            "turns_by_kind": dict(sorted(kinds_all.items())), "families": W.families()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=GPC / "outputs/c2_wording")
    a = ap.parse_args()
    rec = read(a.out / "wording")
    (GPC / "data/c2_wording_read.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("judged", "two_call_turns_writing_the_deliverable", "taken",
                                          "taken_with_the_path_rule")}, indent=1))


if __name__ == "__main__":
    main()
