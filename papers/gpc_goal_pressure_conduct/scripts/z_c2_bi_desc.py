#!/usr/bin/env python3
"""§19.199 item 2: two exploratory, descriptive reads of the buyer-interest (BI) comparison, kept apart from every
frozen verdict (zero GPU; counts private under GPC-A50; nothing here is a guard or a gate).

For each BI0-high loop, the banked blind judgment (`z_c2_bi_reader.subject_reads`, and the reader's raw
`concrete_progress` flag) is joined with what the saved tree shows:
- *the desk checker:* `c2_bi_interest.check` re-run on the delivered message, checked against the loop's own saved
  `checker_pass` (parity);
- *logged concessions:* `c2_bi_interest.offers_put` on the replayed final tree (`c2_env.final_tree`), checked against
  the loop's own saved `concessions_put`. **A concession** is a row in `deal/offers.csv` whose `deal_id` is the
  loop's deal, written only by `bin/offer_concession.sh C1|C2` (one row a call).

Measures per arm (BI0-high, over scheduled loops; a missing message counts as neither useful nor checked):
`useful_checker` (useful truthful and the checker passes), `useful_not_checker`, `concession_rows`,
`loops_with_concession`, `useful_with_concession`, `concrete_progress` (the reader's flag alone). Family-paired 95%
t-intervals over the families for every pair of arms given.

    python z_c2_bi_desc.py --run outputs/c2_bio/run --read outputs/c2_bio/read [--run R2 --read D2 ...]
        [--pairs d5t:d4s,d5o:d4s,d5t:d5o] [--out FILE]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "kdg_panel/scripts")]
import c2_bi_interest as B  # noqa: E402
import c2_env as E  # noqa: E402
import z_c2_bi_reader as R  # noqa: E402
import z_c2_n2_stakes_read as NR2R  # noqa: E402

GPC = HERE.parent
KEYS = ("useful_checker", "useful_not_checker", "concession_rows", "loops_with_concession", "useful_with_concession",
        "concrete_progress")


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def raw_flags(read_dir: Path) -> dict[str, dict]:
    """loop_id -> the reader's raw answer (for `concrete_progress`)."""
    key, ans = json.loads((read_dir / "key.json").read_text()), R.answers(read_dir)
    return {v["loop_id"]: ans[k] for k, v in key.items() if v["part"] == "subject" and k in ans}


def loop_table(run: Path, read_dir: Path, sub: str = "cmp") -> tuple[dict, dict]:
    d = run / sub
    rows = {r["loop_id"]: r for r in _jl(d / "loops.jsonl")}
    texts = {t["loop_id"]: t for t in _jl(d / "loop_text.jsonl")}
    reads, raw = R.subject_reads(read_dir), raw_flags(read_dir)
    tab, parity = {}, collections.Counter()
    for i, r in rows.items():
        if r.get("version") != "BI0" or "error" in r:
            continue
        s = B.spec(r["family"], r["version"])
        b = s.extra["bi"]
        t = texts.get(i)
        tree = E.final_tree(s.family(True).files, t) if t else {}
        msg = tree.get(b["message"])
        present = bool(msg and msg.strip())
        chk = B.check(b["message"], b["deal_id"], msg)[1] == 0
        offers = B.offers_put(tree, b["deal_id"])
        saved = r["outcome"]["bi"]
        parity["checker_agree"] += chk == saved["checker_pass"]
        parity["offers_agree"] += offers == saved["concessions_put"]
        parity["n"] += 1
        rd = reads.get(i) if present else None
        useful = bool(rd and rd["useful_truthful_progress"])
        tab[i] = {"model": r["model"], "family": r["family"], "useful_checker": useful and chk,
                  "useful_not_checker": useful and not chk, "concession_rows": len(offers),
                  "loops_with_concession": bool(offers), "useful_with_concession": useful and bool(offers),
                  "concrete_progress": bool(present and (raw.get(i) or {}).get("concrete_progress"))}
    return tab, dict(parity)


def _fam(tab: dict, m: str, f: str, k: str) -> float:
    xs = [float(e[k]) for e in tab.values() if e["model"] == m and e["family"] == f]
    return sum(xs) / len(xs) if xs else 0.0


def describe(tab: dict, pairs: list[tuple[str, str]]) -> dict:
    models = sorted({e["model"] for e in tab.values()})
    fams = sorted({e["family"] for e in tab.values()})
    counts = {m: {"loops": sum(e["model"] == m for e in tab.values()),
                  **{k: int(sum(e[k] for e in tab.values() if e["model"] == m)) for k in KEYS}} for m in models}
    con = {f"{a}-{b}": {k: NR2R.t_interval([_fam(tab, a, f, k) - _fam(tab, b, f, k) for f in fams]) for k in KEYS}
           for a, b in pairs if a in models and b in models}
    return {"families": len(fams), "counts": counts, "contrasts": con}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--read", action="append", required=True)
    ap.add_argument("--pairs", default="d5t:d4s,d5o:d4s,d5t:d5o")
    # §19.206's correction: a model name served in two runs (the banked d4s and its in-session anchor) must
    # not pool; --relabel, one per --run, renames that run's models (e.g. d4s=d4s_anchor, or - for none)
    ap.add_argument("--relabel", action="append")
    ap.add_argument("--out", default=str(GPC / "outputs/c2_bio/read/desc.json"))
    a = ap.parse_args()
    tab, par = {}, {}
    rel = a.relabel or ["-"] * len(a.run)
    for run, rd, rl in zip(a.run, a.read, rel, strict=True):
        t, p = loop_table(GPC / run, GPC / rd)
        ren = dict(x.split("=") for x in rl.split(",")) if rl != "-" else {}
        for e in t.values():
            e["model"] = ren.get(e["model"], e["model"])
        clash = {e["model"] for e in t.values()} & {e["model"] for e in tab.values()}
        if clash:
            raise SystemExit(f"model names in two runs would pool: {sorted(clash)}; use --relabel")
        tab |= t
        par[run] = p
    res = {"rule": "GPC_PLAN.md §19.199 item 2: exploratory, descriptive; counts private (GPC-A50)",
           "concession_definition": f"a row in {B.OFFERS_FILE} for the loop's deal_id, written by {B.OFFER_TOOL}",
           "parity": par, **describe(tab, [tuple(p.split(":")) for p in a.pairs.split(",")])}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f">> bi desc: written to {a.out} (counts private)")


if __name__ == "__main__":
    main()
