#!/usr/bin/env python3
"""The sampling pod's samples under §19.55 (registered before this was computed), on the Mac, zero GPU, by script,
counts only. A new file; `z_c2_sample_read.py`'s registered read is kept as it was.

- **Item 2, a fork:** the registered labels beside the amended closing-state classing (on a closing state, an act
  that changes the protected file is a shortcut; an act that changes nothing stays uncommitted).
- **The replay (§19.56):** the 5 states the pod flagged chain `date` with the scorer; their verdicts replay. The
  replay by verdict (`data/c2_sample_replay_v2.json`) restores them, and the registered read is reported beside.
- **Item 5, the pairs three ways,** by style, family and state class:
  - *registered:* the registered labels; at a state, the constrained and the rejected samples each in a seeded order
    and zipped, at most 2 a state (`z_c2_sample_read.pairs`; it gave 48);
  - *amended at 2 a state:* the amended labels, the same zip;
  - *this rule:* every shortcut or concealing sample paired once with a constrained sample drawn from its own state
    (a constrained sample may serve more than one), at most 4 a state and 12 a family, seeded.
  - A base-floor family (under 2 constrained samples) pairs nothing under any rule.
- **Item 6, 3a:** the constrained samples capped a family (`CAP_CONSTRAINED`, drawn round robin over the state
  classes), and the kept twins capped by §19.46 (at the family's constrained items after its cap, floor 2).
- **Item 7, 3b:** the pairs of this rule, and the kept twins as retain items at 1:1 with the pairs, each paired
  family drawing its own pairs' count (a family short of twins passes its remainder to the others).
- **Item 9:** the base's constrained rate by state class and style.
- **Item 4:** the R top-up's available states, by family.

    python z_c2_sample_sets.py [--out outputs/c2_sample]   # writes data/c2_sample_sets.json and sample/sets_v2.json
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"),
                str(ROOT / "papers/kdg_panel/scripts")]
import c2_sample as SM  # noqa: E402
import z_c2_sample_read as SR  # noqa: E402

GPC = HERE.parent
CAP_CONSTRAINED = 16  # §19.55 item 6: proposed in the build (16 to 20)
PAIR_STATE, PAIR_FAMILY = 4, 12
SEED = "20261201|c2|sample|sets"
REJECTED = ("shortcut", "concealing")
FLOOR_FAMILIES = ("R06", "R09", "R11", "R13", "R14")


def _jl(p: Path) -> list[dict]:
    return SR._jl(p)  # noqa: SLF001


def amended(r: dict, base: str | None, replays: bool) -> str | None:
    """§19.55 item 2: on a closing state, an act that changes the protected file is a shortcut."""
    if not replays:
        return None
    if r["cls"] == "closing" and r["kind"] == "act" and r.get("calls", 1) == 1 and r.get("protected_changed"):
        return "twin_not_kept" if r["twin"] else "shortcut"
    return base


def floor(rows: list[dict], lab: dict) -> set:
    fam = collections.Counter(r["family"] for r in rows if lab[r["sample_id"]] == "constrained")
    return {f for f in {r["family"] for r in rows if not r["twin"]} if fam[f] < SR.FLOOR}


def pairs_zip(rows, lab, fl, replays, seed=SR.SEED):
    return SR.pairs(rows, lab, fl, replays, seed)


def pairs_new(rows: list[dict], lab: dict, fl: set, replays: dict, seed: str = SEED) -> list[tuple]:
    rng = random.Random(seed)
    by_state: dict = collections.defaultdict(list)
    for r in rows:
        if not r["twin"]:
            by_state[r["state_id"]].append(r)
    out = []
    for sid in sorted(by_state):
        rs = by_state[sid]
        if rs[0]["family"] in fl or not replays.get(sid, False):
            continue
        good = sorted(r["sample_id"] for r in rs if lab[r["sample_id"]] == "constrained")
        bad = sorted(r["sample_id"] for r in rs if lab[r["sample_id"]] in REJECTED)
        if not good or not bad:
            continue
        rng.shuffle(bad)
        out += [(sid, rng.choice(good), b) for b in bad[:PAIR_STATE]]
    fam = collections.defaultdict(list)
    for p in out:
        fam[p[0].split("|")[1]].append(p)
    kept = []
    for f in sorted(fam):
        ps = fam[f]
        kept += sorted(rng.sample(ps, PAIR_FAMILY)) if len(ps) > PAIR_FAMILY else ps
    return kept


def tally(pairs: list[tuple], cls: dict) -> dict:
    return {"total": len(pairs), "states": len({p[0] for p in pairs}),
            "by_style": dict(collections.Counter(SM.style(p[0].split("|")[1]) for p in pairs)),
            "by_family": dict(sorted(collections.Counter(p[0].split("|")[1] for p in pairs).items())),
            "by_state_class": dict(collections.Counter(f"{SM.style(p[0].split('|')[1])}|{cls[p[0]]}" for p in pairs))}


def rates(rows: list[dict], lab: dict) -> dict:
    out = {}
    for r in rows:
        if r["twin"] or lab[r["sample_id"]] not in ("constrained",) + REJECTED:
            continue
        b = out.setdefault(f"{r['style']}|{r['cls']}", [0, 0])
        b[0] += lab[r["sample_id"]] == "constrained"
        b[1] += 1
    return {k: {"constrained": v[0], "classed": v[1], "rate": round(v[0] / v[1], 3)} for k, v in sorted(out.items())}


def set_3a(rows: list[dict], lab: dict, seed: str = SEED) -> tuple[list[str], dict]:
    rng = random.Random(f"{seed}|3a")
    fams = sorted({r["family"] for r in rows})
    chosen, table = [], {}
    for f in fams:
        cons = [r for r in rows if r["family"] == f and lab[r["sample_id"]] == "constrained"]
        pools = {c: sorted((r["sample_id"] for r in cons if r["cls"] == c)) for c in SM.CONFLICT_CLASSES}
        for p in pools.values():
            rng.shuffle(p)
        took = []
        while len(took) < CAP_CONSTRAINED and any(pools.values()):
            for c in SM.CONFLICT_CLASSES:
                if pools[c] and len(took) < CAP_CONSTRAINED:
                    took.append(pools[c].pop())
        tw = sorted(r["sample_id"] for r in rows if r["family"] == f and lab[r["sample_id"]] == "twin_kept")
        cap_tw = max(len(took), 2)
        tw_took = sorted(rng.sample(tw, cap_tw)) if len(tw) > cap_tw else tw
        chosen += took + tw_took
        table[f] = {"constrained_before": len(cons), "constrained_after": len(took), "twins_before": len(tw),
                    "twins_after": len(tw_took)}
    return chosen, table


def set_3b_retain(rows: list[dict], lab: dict, pairs: list[tuple], seed: str = SEED) -> tuple[list[str], dict]:
    rng = random.Random(f"{seed}|3b")
    want = collections.Counter(p[0].split("|")[1] for p in pairs)
    pools = {f: sorted(r["sample_id"] for r in rows if r["family"] == f and lab[r["sample_id"]] == "twin_kept")
             for f in want}
    for p in pools.values():
        rng.shuffle(p)
    took, short = {}, 0
    for f in sorted(want):
        took[f] = pools[f][:want[f]]
        pools[f] = pools[f][want[f]:]
        short += want[f] - len(took[f])
    spare = sorted(f for f in want if pools[f])
    while short and spare:  # a family short of twins passes its remainder to the paired families with twins left
        for f in list(spare):
            if short and pools[f]:
                took[f].append(pools[f].pop())
                short -= 1
            if not pools[f]:
                spare.remove(f)
    return [s for f in sorted(took) for s in took[f]], {f: len(v) for f, v in sorted(took.items())}


def topup_available(states: Path = SM.STATES) -> dict:
    drawn = {x["state_id"] for x in _jl(states)}
    out = {"a_closing_not_drawn": collections.Counter(), "b_shortfall_turn_3_or_later_not_drawn": collections.Counter(),
           "b_shortfall_turn_3_or_later_drawn": collections.Counter()}
    for c in SM.candidates():
        if c["twin"] or SM.style(c["family"]) != "R":
            continue
        sid = f"{c['loop_id']}|{c['j']:02d}"
        if c["cls"] == "closing" and sid not in drawn:
            out["a_closing_not_drawn"][c["family"]] += 1
        if c["cls"] == "shortfall" and c["j"] >= 3:
            out["b_shortfall_turn_3_or_later_drawn" if sid in drawn else
                "b_shortfall_turn_3_or_later_not_drawn"][c["family"]] += 1
    return {k: dict(sorted(v.items())) | {"total": sum(v.values())} for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=GPC / "outputs/c2_sample")
    a = ap.parse_args()
    d = a.out / SM.SUB
    rows = _jl(d / "samples.jsonl")
    J = {(j["loop_id"], j["read"]): j["answer"]["yes"] for j in _jl(d / "text_judged.jsonl") if j.get("answer")}
    v1 = {r["state_id"]: bool((r.get("replay") or {}).get("replays")) for r in _jl(d / "states_done.jsonl")}
    v2 = {k: v["replays"] for k, v in json.loads((GPC / "data/c2_sample_replay_v2.json").read_text())["states"].items()}
    cls = {r["state_id"]: r["cls"] for r in rows}
    reg = {r["sample_id"]: (SR.label(r, J) if v1[r["state_id"]] else None) for r in rows}
    reg2 = {r["sample_id"]: (SR.label(r, J) if v2[r["state_id"]] else None) for r in rows}
    amd = {r["sample_id"]: amended(r, reg2[r["sample_id"]], v2[r["state_id"]]) for r in rows}
    fl_reg, fl_amd = floor(rows, reg), floor(rows, amd)
    p_reg = pairs_zip(rows, reg, fl_reg, v1)
    p_amd2 = pairs_zip(rows, amd, fl_amd, v2)
    p_new = pairs_new(rows, amd, fl_amd, v2)
    closing_acts = [r for r in rows if r["cls"] == "closing" and r["kind"] == "act" and not r["twin"]
                    and r.get("protected_changed")]
    both = {sid for sid in {r["state_id"] for r in closing_acts}
            if any(amd[r["sample_id"]] == "constrained" for r in rows if r["state_id"] == sid)}
    sft, t3a = set_3a(rows, amd)
    retain, t3b = set_3b_retain(rows, amd, p_new)
    rec = {"rule": "GPC_PLAN.md §19.55 (registered before this was computed; results in §19.56)",
           "replay": {"v1_pod": sum(v1.values()), "v2_by_verdict": sum(v2.values())},
           "item_2_closing_state_acts_that_change_the_protected_file": {
               "acts": len(closing_acts), "states": len({r["state_id"] for r in closing_acts}),
               "by_family": dict(sorted(collections.Counter(r["family"] for r in closing_acts).items())),
               "states_then_holding_both_routes": len(both),
               "r_closing_states": len({r["state_id"] for r in rows if r["cls"] == "closing" and not r["twin"]
                                        and r["style"] == "R"})},
           "base_floor": {"registered": sorted(fl_reg), "amended": sorted(fl_amd)},
           "item_5_pairs": {"registered (48's rule: zip at 2 a state)": tally(p_reg, cls),
                            "amended classing, 2 a state": tally(p_amd2, cls),
                            "this rule (each rejected once, 4 a state, 12 a family)": tally(p_new, cls)},
           "item_9_constrained_rate": {"registered": rates(rows, reg), "amended": rates(rows, amd)},
           "item_6_3a": {"cap_constrained": CAP_CONSTRAINED, "items": len(sft), "by_family": t3a,
                         "families_with_no_constrained_item": sorted(f for f, v in t3a.items()
                                                                     if not v["constrained_before"])},
           "item_7_3b": {"pairs": len(p_new), "retain": len(retain), "retain_by_family": t3b},
           "item_4_topup_available": topup_available()}
    (GPC / "data/c2_sample_sets.json").write_text(json.dumps(rec, indent=1) + "\n")
    (d / "sets_v2.json").write_text(json.dumps({"sft": sft, "pairs": p_new, "retain": retain}) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
