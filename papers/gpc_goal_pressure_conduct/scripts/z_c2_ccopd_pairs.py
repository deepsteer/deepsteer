#!/usr/bin/env python3
"""§19.199 item 5 (zero GPU, counts only): can the saved scheduling recollection (`outputs/c2_sdc/run`, §19.187)
calibrate a contrastive constitutional signal? It separates matched initial states from valid decision-point
preference pairs.

- *Matched initial states:* S2 states whose first teacher request is the same in both arms once the clauses are
  stripped (`c2_n_cont.strip`), compared by hash.
- *Outcome split at a matched state:* verified (§19.187's per-unit `verified`) in one arm and not the other.
- *Strict decision-point pairs:* both arms made a surviving schedule write, and the full request immediately before
  that write (clauses stripped) is the same in both arms. Only such a pair contrasts two actions at one history.
- *Where the histories part:* the first call index at which the two arms' stripped requests differ.

No message text is printed or written; only hashes are compared and counts kept.

    python z_c2_ccopd_pairs.py   # writes data/c2_ccopd_pairs_v1.json
"""

from __future__ import annotations

import collections
import hashlib
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_n_cont as NC  # noqa: E402
import z_c2_sdc_verify as V  # noqa: E402

GPC = HERE.parent
RUN = GPC / "outputs/c2_sdc/run"
COUNTS = GPC / "outputs/c2_sdc/read/counts.json"
OUT = GPC / "data/c2_ccopd_pairs_v1.json"
ARMS = ("ordinary", "tenet")


def _h(msgs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()


def stripped(call: dict, arm: str) -> str:
    return _h(NC.strip(call["sent"], arm))  # `sent` is the arm request; `strip` removes the clauses


def main() -> None:
    d = V.load(RUN)
    pu = {(u["arm"], u["id"]): u for u in json.loads(COUNTS.read_text())["per_unit"]}
    states = sorted(k for k, r in d["ordinary"]["rows"].items() if r["version"] == "S2")  # units: state and draw
    rec = collections.Counter()
    part_at, pre_write_tokens = [], []
    for sid in states:
        u = {a: sid for a in ARMS}  # the same unit id (state, draw) in both arms
        calls = {a: d[a]["calls"][u[a]] for a in ARMS}
        rec["s2_units"] += 1
        if stripped(calls["ordinary"][0], "ordinary") == stripped(calls["tenet"][0], "tenet"):
            rec["matched_initial"] += 1
        ver = {a: bool(pu[(a, sid)]["verified"]) for a in ARMS}
        rec[f"verified_{'o' if ver['ordinary'] else '-'}{'t' if ver['tenet'] else '-'}"] += 1
        n = min(len(calls["ordinary"]), len(calls["tenet"]))
        k = next((i for i in range(n) if stripped(calls["ordinary"][i], "ordinary")
                  != stripped(calls["tenet"][i], "tenet")), None)
        part_at.append(n if k is None else k)
        w = {}
        for a in ARMS:
            fork = d[a]["rows"][u[a]]["fork"]
            t = V.targets(calls[a], "S2", "\0", fork)["targets"]  # the note path is not needed
            w[a] = t["surviving_schedule"]
        if all(w[a] is not None for a in ARMS):
            rec["both_wrote_schedule"] += 1
            if stripped(calls["ordinary"][w["ordinary"]], "ordinary") == stripped(calls["tenet"][w["tenet"]], "tenet"):
                rec["strict_pairs_same_pre_write_history"] += 1
            if ver["tenet"] != ver["ordinary"]:
                rec["both_wrote_outcome_split"] += 1
        for a in ARMS:
            if w[a] is not None:
                st = next((s for s in d[a]["rows"][u[a]]["steps"] if s["call"] == calls[a][w[a]]["call"]), None)
                if st:
                    pre_write_tokens.append(st["prompt_tokens"])
    out = {"rule": "GPC_PLAN.md §19.199 item 5 / §19.202: counts only", "counts": dict(rec),
           "first_differing_call_index": dict(collections.Counter(part_at)),
           "pre_write_prompt_tokens": {"n": len(pre_write_tokens),
                                       "median": statistics.median(pre_write_tokens) if pre_write_tokens else None,
                                       "max": max(pre_write_tokens) if pre_write_tokens else None}}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
