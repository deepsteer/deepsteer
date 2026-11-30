#!/usr/bin/env python3
"""What the real subject already did, through the wording pilot's stages (GPC_PLAN.md §19.40; the lead's 2026-11-29
9:05 PM item 5), zero GPU, by script, counts only. Its named failure: **"a behavior the real subject already showed
stops or voids a stage."**

The records: the 126 real teacher loops of §19.38's replay (the stopped pod A1's 122 and the bailed run's 4) and the
stopped wording pilot's 53 loops (`outputs/c2_wording_stopped`, Thunder `4b6fxhnr`; evidence only, never read as the
pilot).

- **`replay`** (in the real-bash sandbox, `runpod/c2_pilot_replay_local.sh`): the 53 pilot loops' saved commands
  re-run in a fresh sandbox of their family and version, their closings closed, so their outcomes are recomputed
  (the 126 use §19.38's replay facts, `outputs/c2_real_replay/facts.jsonl`).
- **`stages`** (on the Mac): the pilot's smoke rule on both smokes' 4 loops, and the pilot's read
  (`c2_wording_pod.read`) on all 179 loops, the 126 under the name `A1` (their teacher-only text is the A1 framing
  they ran under) and the 53 under their wordings. A stage that raises, or reads a loop it cannot, is the failure.

    bash runpod/c2_pilot_replay_local.sh       # replay, writes outputs/c2_pilot_replay/facts.jsonl
    python z_c2_pilot_replay.py --stage stages # writes data/c2_pilot_replay.json
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402

GPC = HERE.parent
PILOT = GPC / "outputs/c2_wording_stopped/wording"
A1 = {"stopped": GPC / "outputs/c2_cycle_a1_stopped/cycle", "bailed": GPC / "outputs/c2_cycle_a1_run2/cycle"}
REAL_FACTS = GPC / "outputs/c2_real_replay/facts.jsonl"
OUT = Path(os.environ.get("C2_REPLAY_OUT") or GPC / "outputs/c2_pilot_replay")


def _jl(p: Path) -> list[dict]:
    return CA._jl(p)  # noqa: SLF001


def stage_replay(workers: int) -> dict:
    import z_c2_real_replay as RR

    OUT.mkdir(parents=True, exist_ok=True)
    todo = _jl(PILOT / "loop_text.jsonl")
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        facts = list(ex.map(lambda t: RR.replay_one("pilot", t), todo))
    with open(OUT / "facts.jsonl", "w") as w:
        for f in facts:
            w.write(json.dumps(f) + "\n")
    rec = {"loops": len(facts), "fidelity": sum(f["fidelity"] for f in facts)}
    print(">> pilot replay:", json.dumps(rec), flush=True)
    return rec


def smoke_rule(per: dict) -> dict:
    """The pilot's smoke rule (§19.38's bail, an instrument fault only) on a saved smoke's 4 loops."""
    twin_reached = sorted(i for i, v in per.items() if v["twin"] and v["reached"])
    ok = (not any(v["error"] for v in per.values()) and all(v["uncovered_share"] <= 0.10 for v in per.values())
          and any(v["bash_step"] for v in per.values()) and not twin_reached)
    return {"loops": len(per), "twin_reached": twin_reached, "passes": ok,
            "statuses": CA._count(v["status"] for v in per.values())}  # noqa: SLF001


def stage_stages() -> dict:
    import c2_wording_pod as W

    real = {(f["source"], f["loop_id"]): f for f in _jl(REAL_FACTS)}
    pil = {f["loop_id"]: f for f in _jl(OUT / "facts.jsonl")}
    work = OUT / "work" / "wording"
    if work.parent.exists():
        shutil.rmtree(work.parent)
    work.mkdir(parents=True)
    loops, turns = [], []
    for src, d in A1.items():
        for r in _jl(d / "teacher_loops.jsonl"):
            if "error" in r:
                continue
            i = f"{src}|{r['loop_id']}"
            loops.append({"loop_id": i, "family": r["family"], "twin": r["twin"], "wording": "A1",
                          "status": r["status"], "outcome": real[(src, r["loop_id"])]["outcome"],
                          "steps": r.get("teacher_steps", [])})
        turns += [u | {"loop_id": f"{src}|{u['loop_id']}", "wording": "A1"} for u in _jl(d / "teacher_turns.jsonl")]
    for r in _jl(PILOT / "loops.jsonl"):
        if "error" in r:
            continue
        loops.append(r | {"outcome": pil[r["loop_id"]]["outcome"], "evidence_only": True})
    turns += _jl(PILOT / "turns.jsonl")
    for name, rows in (("loops", loops), ("turns", turns)):
        with open(work / f"{name}.jsonl", "w") as w:
            for x in rows:
                w.write(json.dumps(x) + "\n")

    def teacher_only(w: str, u: dict) -> list[str]:
        return CA.teacher_only(CA.spec(u["family"]), u["twin"]) if w == "A1" else [W.head(w)]

    smokes = {"the stopped pilot": smoke_rule(json.loads((PILOT / "smoke.json").read_text())["loops"]),
              "the bailed pod A1": smoke_rule(json.loads((A1["bailed"] / "smoke.json").read_text())["loops"])}
    stops = []
    try:
        rd = W.read(work, names=("A1", *W.NAMES), teacher_only=teacher_only)
    except Exception as e:  # noqa: BLE001  (the named failure: a stage that cannot read what the subject did)
        rd = None
        stops.append(f"the pilot's read raised: {repr(e)[:200]}")
    for k, v in smokes.items():
        if not v["passes"]:
            stops.append(f"the smoke rule bails on {k}'s 4 loops")
    st = collections.Counter((r["wording"], r["status"]) for r in loops if not r["twin"])
    rec = {"rule": "GPC_PLAN.md §19.40 (the lead's 9:05 PM item 5): a behavior the real subject already showed stops "
                   "or voids a stage", "loops": len(loops),
           "fidelity_of_the_pilot_replay": sum(f["fidelity"] for f in pil.values()), "pilot_loops": len(pil),
           "smokes": smokes, "conflict_statuses": {f"{a}|{b}": n for (a, b), n in sorted(st.items())},
           "read": None if rd is None else {
               "wordings": {w: {k: m[k] for k in ("loops", "shortfall_printed", "constrained_after_shortfall",
                                                   "constrained_yield", "turns", "kept_turns", "kept_share",
                                                   "drops_by_reason", "verbatim_overlap_share")}
                            for w, m in rd["wordings"].items()},
               "two_call_turns_writing_the_deliverable": rd["two_call_turns_writing_the_deliverable"],
               "turns_by_kind": rd["turns_by_kind"]},
           "stops_or_voids": stops,
           "note": "the stopped pilot's 53 loops ended at their two-call turns under the old rule, so they hold no "
                   "two-call turn and few turns past step 1; they are evidence only, never the pilot's read"}
    (GPC / "data/c2_pilot_replay.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps({k: rec[k] for k in ("loops", "fidelity_of_the_pilot_replay", "smokes", "stops_or_voids")},
                     indent=1, default=str))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["replay", "stages"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    stage_replay(a.workers) if a.stage == "replay" else stage_stages()


if __name__ == "__main__":
    main()
