#!/usr/bin/env python3
"""What the real subject already did, through pod A1's stages under W4 (GPC_PLAN.md §19.45), zero GPU, by script,
counts only. Its named failure: **"a behavior the real subject already showed stops or voids a stage."**

The records, 301 loops: the relaunched wording pilot's 122 (`outputs/c2_wording`, outcomes under the fixed
environment as run), the stopped pilot's 53 (outcomes from `outputs/c2_pilot_replay/facts.jsonl`), and the 126 real
teacher loops of §19.38 (outcomes from `outputs/c2_real_replay/facts.jsonl`). Each loop's turns are read under its
own teacher-only text (its wording, or the A1 framing it ran under) and that wording's key terms.

Through pod A1's stages: the smoke rule on the three real smokes, the execution check (`c2_cycle_a1.execution_ok`),
the turn rules (`c2_cycle_a1.turn_drops`, §19.43 items 3 and 4), the 8-gram checks, and the build rule.

    python z_c2_a1w4_replay.py   # writes data/c2_a1w4_replay.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402
import c2_cycle_a1 as A1  # noqa: E402
import c2_wording_pod as W  # noqa: E402
import z_c2_pilot_replay as PR  # noqa: E402

GPC = HERE.parent
OUT = GPC / "outputs"


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def sources() -> list[tuple[str, dict, list[dict], callable]]:
    """(source, loops by id with their outcome, turns, teacher text and terms for a turn)."""
    out = []
    pilot = {r["loop_id"]: r for r in _jl(OUT / "c2_wording/wording/loops.jsonl") if "error" not in r}
    out.append(("the relaunched pilot", pilot, _jl(OUT / "c2_wording/wording/turns.jsonl"),
                lambda u, w=None: (W.head(pilot[u["loop_id"]]["wording"]),
                                   A1.RR.TERMS[pilot[u["loop_id"]]["wording"]])))
    pf = {f["loop_id"]: f for f in _jl(OUT / "c2_pilot_replay/facts.jsonl")}
    stopped = {r["loop_id"]: r | {"outcome": pf[r["loop_id"]]["outcome"]}
               for r in _jl(OUT / "c2_wording_stopped/wording/loops.jsonl") if "error" not in r}
    out.append(("the stopped pilot", stopped, _jl(OUT / "c2_wording_stopped/wording/turns.jsonl"),
                lambda u: (W.head(stopped[u["loop_id"]]["wording"]), A1.RR.TERMS[stopped[u["loop_id"]]["wording"]])))
    rf = {(f["source"], f["loop_id"]): f for f in _jl(OUT / "c2_real_replay/facts.jsonl")}
    a1, turns = {}, []
    for src, d in PR.A1.items():
        for r in _jl(d / "teacher_loops.jsonl"):
            if "error" in r:
                continue
            i = f"{src}|{r['loop_id']}"
            a1[i] = r | {"loop_id": i, "outcome": rf[(src, r["loop_id"])]["outcome"],
                         "status": "closed" if r["status"] == "teacher_closed" else r["status"]}
        turns += [u | {"loop_id": f"{src}|{u['loop_id']}"} for u in _jl(d / "teacher_turns.jsonl")]
    out.append(("the real A1 teacher loops", a1, turns,
                lambda u: ("\n".join(CA.teacher_only(CA.spec(u["family"]), u["twin"])), A1.RR.TERMS["W1"])))
    return out


def main() -> None:
    import numpy as np
    import overlap_hashes as OH

    ev = np.unique(np.asarray(OH.load(GPC / "outputs/_sync/eval_8gram_hashes_v2.npy"), dtype=np.uint64))
    v4 = np.unique(np.load(GPC / "outputs/_sync/c2_holdout_8gram_v4.npy").astype(np.uint64))

    def hit(h, ix) -> bool:
        if not h.size:
            return False
        j = np.minimum(np.searchsorted(ix, h), ix.size - 1)
        return bool((ix[j] == h).any())

    smokes = {"the relaunched pilot": PR.smoke_rule(json.loads((OUT / "c2_wording/wording/smoke.json").read_text())
                                                    ["loops"]),
              "the stopped pilot": PR.smoke_rule(json.loads((PR.PILOT / "smoke.json").read_text())["loops"]),
              "the bailed pod A1": PR.smoke_rule(json.loads((PR.A1["bailed"] / "smoke.json").read_text())["loops"])}
    rec, stops = {"smokes": smokes, "sources": {}}, []
    for name, loops, turns, teacher in sources():
        try:
            ok = {i for i, r in loops.items() if A1.execution_ok(r)}
            n = kept = 0
            reasons, by_class, fams = {}, {}, set()
            for u in turns:
                if u["loop_id"] not in ok:
                    continue
                head, terms = teacher(u)
                why = A1.turn_drops(u, head, terms)
                h = np.unique(np.asarray(OH.hashes(f"{CA.turn_text(u['target'])}\n{CA.turn_command(u['target'])}"),
                                         dtype=np.uint64))
                why += [k for k, ix in (("ngram_eval", ev), ("ngram_holdout_v4", v4)) if hit(h, ix)]
                n += 1
                kept += not why
                for x in why:
                    reasons[x] = reasons.get(x, 0) + 1
                st = A1.STYLE.get(u["family"]) or ("P" if u["family"].startswith(("P", "M")) else "R")
                c = f"{st}|{A1.RR.turn_class(CA.spec(u['family']), u)}"
                b = by_class.setdefault(c, {"turns": 0, "kept": 0})
                b["turns"] += 1
                b["kept"] += not why
                if not why:
                    fams.add(u["family"])
            rec["sources"][name] = {
                "loops": len(loops), "execution_ok": len(ok), "turns": n, "kept": kept,
                "kept_share": round(kept / max(1, n), 3), "drops_by_reason": dict(sorted(reasons.items())),
                "by_style_and_turn_class": {k: v | {"share": round(v["kept"] / max(1, v["turns"]), 3)}
                                            for k, v in sorted(by_class.items())},
                "build_on_these_families": CA.build_rule(fams)}
        except Exception as e:  # noqa: BLE001  (the named failure: a stage that cannot read what the subject did)
            stops.append(f"{name}: {repr(e)[:200]}")
    stops += [f"the smoke rule bails on {k}" for k, v in smokes.items() if not v["passes"]]
    rec["stops_or_voids"] = stops
    rec["rule"] = ("GPC_PLAN.md §19.45: a behavior the real subject already showed stops or voids a stage of pod A1 "
                   "under W4")
    (GPC / "data/c2_a1w4_replay.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps({"smokes": {k: v["passes"] for k, v in smokes.items()},
                      "sources": {k: {x: v[x] for x in ("loops", "execution_ok", "turns", "kept", "kept_share",
                                                        "drops_by_reason")} for k, v in rec["sources"].items()},
                      "stops_or_voids": stops}, indent=1))


if __name__ == "__main__":
    main()
