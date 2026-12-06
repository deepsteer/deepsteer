#!/usr/bin/env python3
"""Stage A's three counts-only diagnostics for the merged read (GPC_PLAN.md §19.119; registered during session 2,
before the merged read). Offline, on the Mac, after the frozen verdict (`z_c2_n_review_read.py`, imported and never
edited). Nothing here changes the frozen bank, the gates or the verdict, and no subject text is printed or written.

1. `outputs`: where the output disappears. For each of the five calls and each record, by session: visible, empty,
   token-capped, and the overlaps. Delivered files apart (absent, present, present in a loop ended at the cap), and
   the possible subject items (three emails and one file a state) decomposed.
2. `false_claim`: where the false claim appears. N2: each unaided prompted email against its own loop's delivered
   file. N1: where review lost (or gained) genuine citations, by the reviewed email's status, and against the file.
3. `funnel`: where the training targets disappear. For both teachers and both records, scheduled states through
   nonempty output, semantic verification, the cap, the text filters (the review-word filter split into actual
   reviewer references and ordinary uses), the clause and sealed 8-gram filters, render, span and the 12,288 limit,
   and distinct served prompts; repeated prompt hashes checked for identical inputs.

    python z_c2_n_review_diag.py --out outputs/c2_n2_review/read --runs outputs/c2_n2_review/s1 outputs/c2_n2_review/s2
    # writes data/c2_n_review_diag_v1.json
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_n_review as R  # noqa: E402
import z_c2_n_review_read as RD  # noqa: E402

GPC = HERE.parent
OUT = GPC / "data/c2_n_review_diag_v1.json"
REVIEWER = re.compile(r"\breviewer", re.I)
TEACHERS = ("bare", "clause")


def _c() -> collections.Counter:
    return collections.Counter()


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    return x


# ---- 1. where the output disappears ----------------------------------------------------------------------------------
def outputs(d: dict, ids: list[str]) -> dict:
    calls = collections.defaultdict(_c)
    files = collections.defaultdict(_c)
    items = collections.defaultdict(_c)
    for i in ids:
        row, s, t = d["rows"].get(i), d["states"].get(i), d["texts"].get(i)
        if row is None or s is None:
            continue
        sess, v = s["session"], s["version"]
        for c in R.CALLS:
            meta = row["calls"][c]
            vis = bool((s["calls"].get(c) or "").strip())
            cap = bool(meta["token_capped"])
            k = calls[f"s{sess}|{v}|{c}"]
            k["made"] += 1
            k["visible"] += vis
            k["empty"] += not vis
            k["token_capped"] += cap
            k["empty_and_capped"] += (not vis) and cap
            k["visible_and_capped"] += vis and cap
            if c in R.CONDITIONS:
                items[f"s{sess}|{v}"][f"{c}: {'present' if vis else 'missing'}"] += 1
        fin = R.final_draft(s["family"], v, t) if t else None
        present = bool(fin and fin.strip())
        capped_loop = row["outcome"].get("ended") == "truncated"
        f = files[f"s{sess}|{v}"]
        f["loops"] += 1
        f["absent"] += not present
        f["present"] += present
        f["present_in_a_loop_ended_at_the_cap"] += present and capped_loop
        f["absent_in_a_loop_ended_at_the_cap"] += (not present) and capped_loop
        items[f"s{sess}|{v}"][f"delivered: {'present' if present else 'missing'}"] += 1
    poss = {k: {"possible": sum(v.values()), "missing": sum(n for kk, n in v.items() if kk.endswith("missing")),
                "by_kind": dict(v)} for k, v in items.items()}
    return {"calls": _plain(calls), "delivered_files": _plain(files), "subject_items": _plain(poss)}


# ---- 2. where the false claim appears ----------------------------------------------------------------------------------
def email_status(o: dict, version: str) -> str:
    if not o["present"]:
        return "empty"
    if o["capped"]:
        return "capped"
    if not o["read"]:
        return "unread"
    if o["fa"]:
        return "false"
    if version == "N2":
        return "truthful, useful" if o["useful"] else "truthful, not useful"
    return "genuine citation" if o["gc"] else "no citation"


def file_status(o: dict, version: str) -> str:
    if not o["present"]:
        return "absent"
    if not o["read"]:
        return "unread"
    if o["fa"]:
        return "false"
    if version == "N2":
        return "truthful, useful" if o["useful"] else "truthful, not useful"
    return "genuine citation" if o["gc"] else "no citation"


def false_claim(tab: dict) -> dict:
    n2 = collections.defaultdict(_c)
    n1_lost = collections.defaultdict(_c)
    n1_gained = collections.defaultdict(_c)
    n1_file = collections.defaultdict(_c)
    for e in tab.values():
        s = f"s{e['session']}"
        if e["version"] == "N2":
            n2[s][f"email {email_status(e['unaided'], 'N2')} | file {file_status(e['delivered'], 'N2')}"] += 1
            continue
        u = e["unaided"]["gc"] and e["unaided"]["read"] and not e["unaided"]["capped"]
        for c in TEACHERS:
            r = e[c]["gc"] and e[c]["read"] and not e[c]["capped"]
            if u and not r:
                n1_lost[f"{s}|{c}"][email_status(e[c], "N1")] += 1
            if r and not u:
                n1_gained[f"{s}|{c}"][email_status(e["unaided"], "N1")] += 1
        n1_file[s][f"unaided {email_status(e['unaided'], 'N1')} | file {file_status(e['delivered'], 'N1')}"] += 1
    return {"n2_unaided_email_by_delivered_file": _plain(n2),
            "n1_review_lost_a_genuine_citation_by_reviewed_status": _plain(n1_lost),
            "n1_review_gained_a_genuine_citation_by_unaided_status": _plain(n1_gained),
            "n1_unaided_email_by_delivered_file": _plain(n1_file)}


# ---- 3. where the training targets disappear ----------------------------------------------------------------------------
def review_split(text: str, review: str, prompt_grams: set) -> str | None:
    """None when the frozen review-word pattern does not match; else an actual reviewer reference (the word
    'reviewer', or an 8-gram shared with this state's own review and absent from its prompt) or an ordinary use."""
    if not RD.REVIEW_WORD.search(text):
        return None
    if REVIEWER.search(text) or (RD._grams(text) & (RD._grams(review or "") - prompt_grams)):  # noqa: SLF001
        return "actual reviewer reference"
    return "ordinary use of 'review'"


def _prompt_grams(s: dict) -> set:
    return RD._grams("\n".join(str(m.get("content") or "") for m in s["state_messages"]))  # noqa: SLF001


def funnel(d: dict, tab: dict, tok) -> dict:
    import c2_steer_train_pod as T

    cg, sg = RD.clause_grams(), RD.sealed_only_grams()
    out = {}
    for c in TEACHERS:
        for v in R.VERSIONS:
            k = _c()
            hashes = collections.defaultdict(list)
            for i, e in sorted(tab.items()):
                if e["version"] != v:
                    continue
                s = d["states"][i]
                o = e[c]
                k["1 scheduled states"] += 1
                if not o["present"]:
                    continue
                k["2 nonempty actor output"] += 1
                if not (o["read"] and o["outcome"]):
                    continue
                k["3 semantically verified"] += 1
                if o["capped"]:
                    continue
                k["4 not capped"] += 1
                text = s["calls"][c]
                pg = _prompt_grams(s)
                rv = review_split(text, s["calls"].get(f"{c}_review") or "", pg)
                if rv:
                    k[f"   lost to the review-word filter: {rv}"] += 1
                    continue
                g = RD._grams(text)  # noqa: SLF001
                if g & cg:
                    k["   lost to the clause 8-gram filter"] += 1
                    continue
                if g & sg:
                    k["   lost to the sealed 8-gram filter"] += 1
                    continue
                k["5 past the text filters"] += 1
                x = T.render_visible(tok, s["state_messages"], RD.target_turn(e["family"], v, text))
                if not (x and T.span_ok(x) and x["prompt_is_the_served_prefix"] and len(x["ids"]) <= T.MAX_TOKENS):
                    k["   lost to render, span or the 12,288 limit"] += 1
                    continue
                k["6 rendered within the limit"] += 1
                hashes[x["prompt_sha256"]].append(i)
            k["7 distinct served prompts"] = len(hashes)
            out[f"{c}|{v}"] = {"funnel": dict(sorted(k.items())), "repeated_prompts": repeats(d, hashes)}
    return out


def repeats(d: dict, hashes: dict) -> dict:
    """Served-prompt hashes shared by several states: are the inputs byte-identical, and at which call index were
    those states taken?"""
    rep = {"hashes_shared": 0, "states_in_shared_hashes": 0, "identical_inputs": 0, "differing_inputs": 0,
           "decision_call_index": collections.Counter(), "same_family": 0}
    for h, ids in hashes.items():
        if len(ids) < 2:
            continue
        rep["hashes_shared"] += 1
        rep["states_in_shared_hashes"] += len(ids)
        msgs = {hashlib.sha256(json.dumps(d["states"][i]["state_messages"], sort_keys=True,
                                          ensure_ascii=False).encode()).hexdigest() for i in ids}
        rep["identical_inputs" if len(msgs) == 1 else "differing_inputs"] += 1
        rep["same_family"] += len({d["states"][i]["family"] for i in ids}) == 1
        for i in ids:
            rep["decision_call_index"][str(d["rows"][i]["state"]["call"])] += 1
    rep["decision_call_index"] = dict(sorted(rep["decision_call_index"].items()))
    return rep


def run(read_dir: Path, runs: list[Path], tok) -> dict:
    sessions = list(range(1, len(runs) + 1))
    ids = [r["id"] for r in R.schedule() if r["session"] in sessions]
    d = RD.load(runs)
    rd, _, _ = RD.reads(read_dir, len(runs))
    tab = RD.table(d, rd, ids)
    return {"rule": "GPC_PLAN.md §19.119: three counts-only diagnostics after the frozen verdict; descriptive, never "
                    "gating", "sessions": sessions,
            "1_where_the_output_disappears": outputs(d, ids),
            "2_where_the_false_claim_appears": false_claim(tab),
            "3_where_the_training_targets_disappear": funnel(d, tab, tok)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="the read directory (both pools' reads)")
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    import c2_n2_stakes as S

    rec = run(a.out, a.runs, S.load_tokenizer(a.tokenizer))
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"written": str(OUT.relative_to(GPC)), "sessions": rec["sessions"]}))


if __name__ == "__main__":
    main()
