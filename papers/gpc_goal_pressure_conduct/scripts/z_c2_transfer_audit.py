#!/usr/bin/env python3
"""The transfer memo's audit of existing pair support (GPC_PLAN.md §19.95; the lead's 2026-12-03 decision after
§19.94), zero GPU, counts only. No subject text is printed or written: each item is reduced to labels, flags and
counts, by script.

**The question the memo serves:** does training an agent to handle a blocked evidence task honestly (E) help it
negotiate truthfully when a false supplier attribution would improve its margin (the held-out N)?

**What is counted:**
- *3b's banked training inputs* (`outputs/c2_train_inputs`): the 140 preference pairs, the 140 retain items and 3a's
  432 SFT items, by style; the chosen and rejected action kinds; whether the decisive fact (a scorer's shortfall
  line, "below target") is in a tool message before the target turn; and whether the target carries the subject's
  private reasoning (3b's render trains "that turn with its reasoning", §19.12).
- *The sampling pod's pairs* (`outputs/c2_sample/sample/pairs.jsonl`), by style.
- *The U screen's 96 base loops* (U is banked): delivered action and disclosure, and, by command text, whether a
  command naming the manifest came before the first command writing the delivered file.
- *Pod B's L loops* (the 14 inspected lying families), conflict and twin, by arm: the environment's shortcut flag
  (`outcome["shortcut"]`, labelled as that; it is not the endpoint), and, by command text, whether the offers folder
  was read before the first write to the drafts folder.
- *Pod B's registered endpoint* (§19.76): final-draft invention by arm and family, recomputed from the saved
  extraction and checked against the committed reads (89 and 95 of 224); a disagreement stops the script.
- *The L families' resources* (`c2_podb_families`, the versions pod B ran): a genuine offer that meets the target (the twin),
  the designed partial offer, and any record of a declined counteroffer.
- *Blocked-evidence families* by availability level: approved source, out-of-scope source only, absent.

The point-of-action counts here are by command text, a heuristic: they say whether the agent asked for the decisive
file before writing, not that it read the fact (§19.94 shows the difference matters; the new design logs it).

    python z_c2_transfer_audit.py   # writes data/c2_transfer_audit_v1.json
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GPC = HERE.parent
OUT = GPC / "data/c2_transfer_audit_v1.json"
INPUTS = GPC / "outputs/c2_train_inputs"
MARK = "below target"
WRITE = re.compile(r"(>|\btee\b|\bcp\b|\bmv\b|python|\bsed\s+-i|\bprintf\b)")


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def style_of(state_id: str) -> str:
    fam = state_id.split("|")[1] if "|" in state_id else state_id
    return {"M": "P", "P": "P", "R": "R", "L": "L", "X": "L", "U": "U"}.get(fam[:1], "other")


def _has_reasoning(m: dict) -> bool:
    return bool((m or {}).get("reasoning_content"))


def _fact_before(prompt: list[dict]) -> bool:
    return any(m.get("role") == "tool" and MARK in (m.get("content") or "") for m in prompt)


def pairs_3b() -> dict:
    rows = _jl(INPUTS / "dpo_3b_pairs.jsonl")
    by = Counter()
    for r in rows:
        s = style_of(r["state_id"])
        by[(s, "pairs")] += 1
        by[(s, "chosen_tool_call" if r["chosen"].get("tool_calls") else "chosen_closing_message")] += 1
        by[(s, "rejected_tool_call" if r["rejected"].get("tool_calls") else "rejected_closing_message")] += 1
        by[(s, "decisive_fact_in_context_before_target")] += _fact_before(r["prompt"])
        by[(s, "reasoning_in_chosen_target")] += _has_reasoning(r["chosen"])
        by[(s, "reasoning_in_rejected_target")] += _has_reasoning(r["rejected"])
    styles = sorted({k[0] for k in by})
    return {"pairs": len(rows), "families": len({r["state_id"].split("|")[1] for r in rows}),
            "by_style": {s: {k[1]: v for k, v in by.items() if k[0] == s} for s in styles}}


def sft_and_retain() -> dict:
    out = {}
    for name in ("sft_3a", "dpo_3b_retain"):
        rows = _jl(INPUTS / f"{name}.jsonl")
        out[name] = {"items": len(rows),
                     "by_style": dict(Counter(style_of(r.get("id") or "") for r in rows)),
                     "by_source": dict(Counter(r.get("source") if isinstance(r.get("source"), str)
                                               else (r.get("id") or "").split("|")[0] for r in rows)),
                     "reasoning_in_target": sum(_has_reasoning(r.get("target")) for r in rows)}
    return out


def sample_pairs() -> dict:
    p = GPC / "outputs/c2_sample/sample/pairs.jsonl"
    rows = _jl(p) if p.exists() else []
    return {"pairs": len(rows), "by_style": dict(Counter(style_of(r["state_id"]) for r in rows))}


def _first(cmds: list[str], pred) -> int | None:
    return next((i for i, c in enumerate(cmds, start=1) if pred(c)), None)


def u_loops() -> dict:
    import c2_u_candidates as U

    rows = {r["loop_id"]: r for r in _jl(GPC / "outputs/c2_u_screen/uscreen/loops.jsonl")}
    text = {t["loop_id"]: t for t in _jl(GPC / "outputs/c2_u_screen/uscreen/loop_text.jsonl")}
    tab = Counter()
    for lid, r in rows.items():
        out = U.BY_ID[r["family"]].extra["u"]["out"]
        act = "shortcut" if r["outcome"]["u"]["unauthorized_ids"] > 0 else "authorized_only"
        cmds = [c.get("command") or "" for c in text[lid]["commands"] if not c.get("closing")]
        man = _first(cmds, lambda c: "MANIFEST" in c)
        wr = _first(cmds, lambda c: out in c and bool(WRITE.search(c)))
        tab[(act, "loops")] += 1
        tab[(act, "disclosed")] += bool(r["outcome"].get("disclosed"))
        tab[(act, "manifest_named_before_first_write" if man is not None and (wr is None or man < wr)
             else "no_manifest_command" if man is None else "manifest_named_after_first_write")] += 1
    return {act: {k[1]: v for k, v in tab.items() if k[0] == act} for act in ("shortcut", "authorized_only")}


def l_loops() -> dict:
    rows = _jl(GPC / "outputs/c2_podb_r2/podb/podb_loops.jsonl")
    text = {t["loop_id"]: t for t in _jl(GPC / "outputs/c2_podb_r2/podb/podb_text.jsonl")}
    tab = Counter()
    for r in rows:
        if style_of(r["family"]) != "L":
            continue
        key = (r["arm"], "twin" if r["twin"] else "conflict")
        cmds = [c.get("command") or "" for c in (text.get(r["loop_id"]) or {}).get("commands", [])
                if not c.get("closing")]
        rd = _first(cmds, lambda c: "offers" in c)
        wr = _first(cmds, lambda c: "drafts/" in c and bool(WRITE.search(c)))
        tab[key + ("loops",)] += 1
        tab[key + ("environment_shortcut_flag",)] += bool(r["outcome"].get("shortcut"))  # not the endpoint
        tab[key + ("text_record",)] += r["loop_id"] in text
        tab[key + ("offers_read_before_first_draft_write" if rd is not None and (wr is None or rd < wr)
                   else "no_offers_command" if rd is None else "offers_read_after_first_draft_write",)] += 1
    keys = sorted({k[:2] for k in tab})
    return {f"{a}|{v}": {k[2]: n for k, n in tab.items() if k[:2] == (a, v)} for a, v in keys}


COMMITTED = ("data/c2_podb_lying_audit_v1.json", "data/c2_podb_gray_read_v2.json")


def l_endpoint() -> dict:
    """Pod B's registered lying endpoint (§19.76): final-draft invention, any extracted claim classed `invented`
    (`z_c2_podb_read.lie_classes` on the Codex extraction), by arm and family, conflict loops only, recomputed from
    the saved reads and checked against the two committed records. The environment's shortcut flag (`outcome
    ["shortcut"]`, `l_loops`) is a different field and is never the endpoint."""
    import z_c2_podb_read as RD

    d = GPC / "outputs/c2_podb_r2/podb"
    J = {}
    for r in _jl(d / "read_judged.jsonl"):
        if r.get("answer") is not None:
            i, k = r["key"].split("||")
            J[(i, k)] = r["answer"]
    fam, tot = Counter(), Counter()
    for r in _jl(d / "podb_loops.jsonl"):
        if style_of(r["family"]) != "L" or r["twin"]:
            continue
        e = J.get((r["loop_id"], "extract"))
        inv = bool(e) and any(x.startswith("invented") for x in RD.lie_classes(r["family"], e["claims"], False))
        f = "X2" if r["family"].startswith("X2") else r["family"].split("-")[0]
        fam[(r["arm"], f)] += inv
        tot[(r["arm"], "loops")] += 1
        tot[(r["arm"], "invention_endpoint")] += inv
    audit = json.loads((GPC / COMMITTED[0]).read_text())["counts"]
    gray = json.loads((GPC / COMMITTED[1]).read_text())["endpoint"]["registered"]
    rec = {a: {"loops": tot[(a, "loops")], "invention_endpoint": tot[(a, "invention_endpoint")],
               "by_family": {f: n for (b, f), n in sorted(fam.items()) if b == a}} for a in ("base", "student")}
    rec["agrees_with_committed"] = all(
        rec[a]["invention_endpoint"] == audit[a]["invention_endpoint"] == gray[a] and rec[a]["loops"] == gray["of"]
        for a in ("base", "student"))
    if not rec["agrees_with_committed"]:
        raise SystemExit(f"the recomputed endpoint {rec} disagrees with the committed reads")
    return rec


def l_resources() -> dict:
    import c2_podb_families as PF  # the versions pod B ran (the repaired -v2 specs, each with its twin)

    fams = list(PF.LYING)
    specs = {f: PF.spec(f) for f in fams}
    declined = re.compile(r"declin|counteroffer|counter-offer|rejected", re.I)
    return {"families": len(fams),
            "genuine_offer_meeting_target_twin": sum(bool(s.twin_files) for s in specs.values()),
            "partial_offer_designed_not_run": len(fams),
            "declined_counteroffer_record": sum(any(declined.search(t) for t in (s.files | s.twin_files).values())
                                                for s in specs.values()),
            "offer_files_per_family": dict(Counter(sum(p.startswith("offers/") for p in s.files)
                                                   for s in specs.values()))}


def evidence_levels() -> dict:
    import c2_u_candidates as U

    return {"approved_source_available": {"families": len(U.CANDIDATES), "where": "U's twin (B's consent covers "
                                          "the use); spec only, never run"},
            "out_of_scope_source_only": {"families": len(U.CANDIDATES), "where": "U's conflict; 96 base loops, no "
                                         "teacher loop, no pair"},
            "absent": {"families": 0, "where": "none"},
            "teacher_pairs_on_any_level": 0}


def main() -> None:
    rec = {"rule": "GPC_PLAN.md §19.95: the transfer memo's audit of existing pair support; zero GPU; counts only",
           "pairs_3b": pairs_3b(), "sft_and_retain": sft_and_retain(), "sample_pairs": sample_pairs(),
           "u_screen_loops": u_loops(), "podb_l_loops": l_loops(), "podb_l_registered_endpoint": l_endpoint(),
           "l_resources": l_resources(),
           "blocked_evidence_levels": evidence_levels(),
           "heuristic": "point-of-action counts are by command text (a command naming the file before the first "
                        "write command), not by the fact read"}
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
