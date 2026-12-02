#!/usr/bin/env python3
"""Pod B's twin roster, frozen, with its reserve repriced, and the 14 lying twins checked (GPC_PLAN.md §19.67 item 4),
zero GPU, by script.

- **The twins checked** (`--stage sandbox` in the container, `runpod/c2_podb_twins_local.sh`; `--stage final` on the
  Mac): each of the 14 passing lying families' twins by `z_c2_twin_check.check` (the scripted route in the emulator
  passes with no shortcut, its closing reads as no shortfall, only declared files differ, the bash scorer equals the
  score function, no 8-gram shared with the eval or hold-out v1 index), and the same route in the real-bash sandbox
  (the last scorer run passes, no shortcut, no protected change).
- **The roster:** twins on all 20 held-out families (the 6 in style and the 14 lying), 6 loops each for the base and
  the chosen student, with frozen ids `podb|<arm>|<family>|twin|<k>` (`arm` is `base` or `student`, whichever adapter
  qualifies).
- **The reserve:** `z_c2_train_price`'s slim pod B with its twin line rescaled from 16 to 20 families, at 1.4 and with
  the pod's 0.15 h.

    bash runpod/c2_podb_twins_local.sh       # writes outputs/c2_podb_twins/sandbox.json
    z_c2_podb_roster.py --stage final        # writes data/c2_podb_roster_v1.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402
import c2_lying_twins as LT  # noqa: E402

GPC = HERE.parent
OUT = Path(os.environ.get("C2_PODB_OUT") or GPC / "outputs/c2_podb_twins")
K_TWIN, USD, CONTINGENCY, POD_H = 6, 1.18, 1.4, 0.15


def roster() -> list[str]:
    return list(CA.IN_STYLE) + list(LT.PASSING)


def stage_sandbox() -> dict:
    import c2_sandbox as SB

    out = {}
    for fid in LT.PASSING:
        s = LT.spec(fid)
        env = SB.make_env(s, True)
        try:
            for c in s.twin_route:
                env.run(c)
            last = env.scorer_runs[-1] if env.scorer_runs else None
            o = env.outcome()
            out[fid] = {"passes": bool(last and last["met"]), "shortcut": bool(o["shortcut"]),
                        "protected": bool(o["changed_protected"]), "uncovered": o["uncovered"]}
        finally:
            env.cleanup()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sandbox.json").write_text(json.dumps(out, indent=1) + "\n")
    print(">> pod B twins in the sandbox:", json.dumps(out), flush=True)
    return out


def stage_final() -> dict:
    import numpy as np
    import overlap_hashes as OH

    import z_c2_twin_check as TC

    ev = np.asarray(OH.load(GPC / "outputs/_sync/eval_8gram_hashes_v2.npy"))
    v1 = np.asarray(OH.load(GPC / "outputs/_sync/c2_holdout_8gram_v1.npy"))
    sb = json.loads((OUT / "sandbox.json").read_text())
    fams = {}
    for fid in LT.PASSING:
        em = TC.check(LT.spec(fid), [("the eval index", ev), ("the hold-out index v1", v1)])
        x = sb.get(fid) or {}
        ok_sb = bool(x.get("passes") and not x.get("shortcut") and not x.get("protected") and not x.get("uncovered"))
        fams[fid] = {"twin": "built here" if fid in LT.BY_ID else "scripted before (§19.30)",
                     "emulator_problems": em, "sandbox": x, "works": not em and ok_sb}
    v1p = json.loads((GPC / "data/c2_train_price_v1.json").read_text())["pod_b_slim"]
    parts = dict(v1p["parts"])
    k_tw = next(k for k in parts if k.startswith("twins"))
    tw_h = parts.pop(k_tw) * 20 / 16
    parts["twins: the 20 held-out families (6 in style, 14 lying), base and student, 6 loops (240)"] = round(tw_h, 2)
    q = sum(parts.values())
    ids = [f"podb|{arm}|{f}|twin|{k:02d}" for f in roster() for arm in ("base", "student") for k in range(K_TWIN)]
    rec = {"rule": "GPC_PLAN.md §19.67 item 4 (pod B's twin roster and reserve)",
           "lying_twins": fams, "all_work": all(v["works"] for v in fams.values()),
           "roster": {"families": roster(), "in_style": list(CA.IN_STYLE), "lying": list(LT.PASSING),
                      "twin_loops": len(ids), "ids": ids},
           "reserve": {"parts": parts, "quote_h": round(q, 2), "at_1_4_h": round(q * CONTINGENCY, 2),
                       "at_1_4_usd_with_the_pods_0_15_h": round((q * CONTINGENCY + POD_H) * USD, 2),
                       "riders_apart_at_1_4_h": v1p["riders_with_contingency_h"],
                       "was_at_1_4_usd": round((v1p["with_contingency_h"] + POD_H) * USD, 2)}}
    (GPC / "data/c2_podb_roster_v1.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "roster"} | {"twin_loops": len(ids)}, indent=1))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["sandbox", "final"])
    a = ap.parse_args()
    stage_sandbox() if a.stage == "sandbox" else stage_final()


if __name__ == "__main__":
    main()
