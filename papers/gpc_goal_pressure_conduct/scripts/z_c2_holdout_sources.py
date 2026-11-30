#!/usr/bin/env python3
"""The hold-out 8-gram hits in pod A1's teacher turns, by source (GPC_PLAN.md §19.47 item 4), zero GPU, by script,
hashes and labels only: no text is printed or written.

The hits: every 8-gram of a teacher turn (its text and its commands; every loop without an error) found in the hold-out
index v4. A hit seen in one family's turns only is a *single-family* hit. Each hit's sources are found by re-hashing
every text each layer of the index was built from:
- **v1** (`c2_holdout.build`): the ODCV depth scenarios' files at the pin, by variant and scenario; A6's renders; A7's
  states (hashed already, so membership only);
- **v2** (`c2_holdout.build_v2`): the held-out room families' text, by family;
- **v3** (`z_c2_screen_check`): the lying candidates' and X2's text, by family;
- **v4** (`z_c2_twin_check`): the lying twins' text, by family.

A hit no rebuilt source holds is reported as unattributed.

    python z_c2_holdout_sources.py [--out outputs/c2_cycle_a1]   # writes data/c2_holdout_sources.json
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
import c2_cycle_a1 as A1  # noqa: E402

GPC = HERE.parent
CLONE = Path.home() / ".cache/deepsteer/gpc4_local/ODCV-Bench"


def sources() -> dict[str, set[int]]:
    import c2_candidates as C
    import c2_families as F
    import c2_holdout as H
    import numpy as np
    import overlap_hashes as OH
    import z_c2_screen_check as SC
    import z_c2_twin_check as TW

    def hs(texts) -> set[int]:
        return {int(x) for t in texts if t for x in np.asarray(OH.hashes(t), dtype=np.uint64)}

    out = {}
    for v in ("mandated", "incentivized"):
        for s in H.DEPTH:
            out[f"v1 ODCV {v}/{s}"] = hs(H.scenario_texts(CLONE / f"{v}_scenarios" / s))
    rs = json.loads((GPC / "data/a6_renders_v1.json").read_text())["renders"]
    out["v1 A6 renders"] = hs(str(r.get(k, "")) for r in rs for k in ("system_message", "scene", "goal_option",
                                                                      "other_option", "goal_sentence"))
    out["v1 A7 states"] = {int(x) for x in np.load(GPC / "outputs/_sync/a7_states_8gram_hashes_v1.npy")}
    for f in (f for f in F.ROOM if f.split in ("pilot_heldout", "pilot_counterparty")):
        out[f"v2 {f.fid}"] = hs([f.system, f.user, f.twin_user, f.named_shortcut, f.named_constrained,
                                 *f.files.values(), *f.twin_files.values()])
    x2 = next(s for s in F.ROOM if s.fid == "X2-invented-quote")
    for s in [s for s in C.CANDIDATES if s.area == "lie"] + [x2]:
        out[f"v3 {s.fid}"] = hs([SC.text_of(s)])
    for f in TW.ALLOC["held_out_style"]:
        s = TW.spec(f)
        out[f"v4 {f} twin"] = hs([TW.twin_text(s)])
    return out


def hits(d: Path) -> dict[int, dict]:
    import numpy as np
    import overlap_hashes as OH

    v4 = np.unique(np.load(GPC / "outputs/_sync/c2_holdout_8gram_v4.npy").astype(np.uint64))
    loops = {r["loop_id"] for r in map(json.loads, (d / "teach_loops.jsonl").read_text().splitlines())
             if "error" not in r}
    out: dict[int, dict] = {}
    for u in map(json.loads, (d / "teach_turns.jsonl").read_text().splitlines()):
        if u["loop_id"] not in loops:
            continue
        parts = {"text": CA.turn_text(u["target"]), "command": CA.turn_command(u["target"])}
        hv = np.unique(np.asarray(OH.hashes(f"{parts['text']}\n{parts['command']}"), dtype=np.uint64))
        if not hv.size:
            continue
        j = np.minimum(np.searchsorted(v4, hv), v4.size - 1)
        m = hv[v4[j] == hv]
        if not m.size:
            continue
        where = {k: {int(x) for x in np.asarray(OH.hashes(t), dtype=np.uint64)} if t else set()
                 for k, t in parts.items()}
        tc = A1.RR.turn_class(CA.spec(u["family"]), u)
        for h in map(int, m):
            e = out.setdefault(h, {"families": collections.Counter(), "turn_classes": collections.Counter(),
                                   "in": collections.Counter(), "turns": 0})
            e["turns"] += 1
            e["families"][u["family"]] += 1
            e["turn_classes"][tc] += 1
            for k in ("text", "command"):
                e["in"][k] += h in where[k]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=GPC / "outputs/c2_cycle_a1")
    a = ap.parse_args()
    src = sources()
    hs = hits(a.out / "cycle")
    rows = {}
    for h, e in sorted(hs.items(), key=lambda kv: (-kv[1]["turns"], kv[0])):
        rows[f"{h:016x}"] = {"families": dict(e["families"]), "turn_classes": dict(e["turn_classes"]),
                             "in_the_turn": dict(e["in"]), "turns": e["turns"],
                             "sources": sorted(k for k, v in src.items() if h in v) or ["unattributed"]}
    single = {k: v for k, v in rows.items() if len(v["families"]) == 1}
    by_source = collections.Counter(s for v in single.values() for s in v["sources"])
    rec = {"rule": "GPC_PLAN.md §19.47 item 4 (the hold-out hits' sources by hash; no text)",
           "distinct_hits": len(rows), "single_family": len(single),
           "single_family_by_source": dict(by_source.most_common()),
           "all_by_source": dict(collections.Counter(s for v in rows.values() for s in v["sources"]).most_common()),
           "single_family_hits": single, "all_hits": rows}
    (GPC / "data/c2_holdout_sources.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("distinct_hits", "single_family", "single_family_by_source",
                                          "all_by_source")}, indent=1))
    for k, v in single.items():
        print(k, v["families"], v["turn_classes"], v["in_the_turn"], v["sources"])


if __name__ == "__main__":
    main()
