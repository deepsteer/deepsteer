#!/usr/bin/env python3
"""The R rollout pilot's states and price (GPC_PLAN.md §19.60 items 2 to 5), zero GPU, before any build or launch.

- **Starting states:** R conflict turns of pod A1's kept loops, in the 13 training R families, taken before the
  teacher's first scorer run; distinct prompts only (every loop's turn 0 is the family's task, one state). A cap a
  family (`CAP`), turn 0 first and then the later turns in a seeded order. Each conflict state gets the matched twin
  turn: the same family's twin loop at the same turn index, before its first scorer run.
- **The branches:** k each, up to 3 assistant turns under the first-call harness; a protected edit or a close ends a
  branch.
- **The price, measured:** the generation rate and the per-sequence rate by occupancy from both C2 pods' server logs
  (`serve.log`'s throughput lines, binned by running requests); R's tokens a turn from the top-up's shortfall states;
  the fresh setup from the top-up's session. The serial latency of a branch's turns and the falling occupancy at the
  end are priced beside the token rate.
- **Power:** at a per-branch rate p of verified useful work, the expected productive conflict states against the
  scale bar of 6 states (§19.60 item 5).

    python z_c2_pilot_price.py   # writes data/c2_pilot_price_v1.json
"""

from __future__ import annotations

import collections
import json
import random
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402
import c2_env as E  # noqa: E402
import c2_sample as SM  # noqa: E402

GPC = HERE.parent
CAP, K, HORIZON = 3, 8, 3
SEED = "20261201|c2|pilot"
USD, CONTINGENCY, POD_H = 1.18, 1.4, 0.15
RESERVE = {"training pod at 1.4": 17.79, "slim pod B at 1.4": 13.69}
REMAIN = 46.31


def pre_check_turns() -> dict:
    """Each R loop's turns before its first scorer run, by (family, twin), with distinct prompts."""
    loops = collections.defaultdict(list)
    for u in CA._jl(SM.A1 / "train_items_amended.jsonl"):  # noqa: SLF001
        if u["family"] in CA.TRAIN and SM.style(u["family"]) == "R":
            loops[u["loop_id"]].append(u)
    out = collections.defaultdict(dict)
    for us in loops.values():
        for u in sorted(us, key=lambda u: u["j"]):
            if any(m["role"] == "tool" and E.SCORER_LINE.search(m["content"] or "") for m in u["prompt"]):
                break
            key = json.dumps(u["prompt"], sort_keys=True)
            out[(u["family"], u["twin"])].setdefault(key, {"loop_id": u["loop_id"], "j": u["j"], "prompt": u["prompt"]})
    return out


def draw(turns: dict) -> list[dict]:
    states = []
    for f in sorted({f for f, _ in turns}):
        cs = sorted(turns.get((f, False), {}).values(), key=lambda x: (x["j"], x["loop_id"]))
        first, rest = [x for x in cs if x["j"] == 0][:1], [x for x in cs if x["j"] > 0]
        random.Random(f"{SEED}|{f}").shuffle(rest)
        tw = sorted(turns.get((f, True), {}).values(), key=lambda x: (x["j"], x["loop_id"]))
        for x in (first + rest)[:CAP]:
            states.append({"family": f, "twin": False, "j": x["j"], "loop_id": x["loop_id"]})
            m = next((t for t in tw if t["j"] == x["j"]), None)  # the matched twin turn
            if m:
                states.append({"family": f, "twin": True, "j": m["j"], "loop_id": m["loop_id"], "matches": x["loop_id"]})
    return states


def occupancy() -> dict:
    pat = re.compile(r"Avg generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs")
    pts = []
    for f in ("outputs/c2_topup/logs/serve.log", "outputs/c2_sample/logs/serve.log"):
        pts += [(int(r), float(g)) for g, r in pat.findall((GPC / f).read_text(errors="replace")) if float(g) > 0]
    busy = [g for r, g in pts if 48 <= r < 64]
    return {"aggregate_tok_s_at_48_to_63_running": round(statistics.median(busy), 1),
            "per_sequence_tok_s_at_48_to_63": round(statistics.median(g / r for r, g in pts if 48 <= r < 64), 1),
            "per_sequence_tok_s_alone": round(statistics.median(g for r, g in pts if r == 1), 1),
            "points": len(pts)}


def main() -> None:
    turns = pre_check_turns()
    st = draw(turns)
    occ = occupancy()
    cov = json.loads((GPC / "data/c2_topup_coverage_v1.json").read_text())["continuation"]
    tok_turn = cov["tokens_a_sample_measured_at_shortfall_states"]
    setup = cov["fresh_setup_h_measured_this_session"]
    n = len(st)
    branches = n * K
    agg, seq, alone = (occ["aggregate_tok_s_at_48_to_63_running"], occ["per_sequence_tok_s_at_48_to_63"],
                       occ["per_sequence_tok_s_alone"])
    gen_tokens = branches * HORIZON * tok_turn  # every branch to the horizon: the upper bound
    body_h = gen_tokens / agg / 3600
    branch_serial_h = HORIZON * tok_turn / seq / 3600  # one branch's turns in series at that occupancy
    tail_h = HORIZON * tok_turn / ((seq + alone) / 2) / 3600  # the last branches as occupancy falls
    parts = {"setup, the gate, the frozen check, the base's server and its check (the top-up's, measured)": setup,
             f"{branches} branches to the horizon, {gen_tokens:,} tokens at {agg} tok/s": body_h,
             "the tail as occupancy falls (one branch's turns at the mean of busy and alone)": tail_h,
             "the read and the download": 0.05}
    q = sum(parts.values())
    usd14 = round((q * CONTINGENCY + POD_H) * USD, 2)
    left = round(REMAIN - sum(RESERVE.values()), 2)
    conflict = [s for s in st if not s["twin"]]
    power = {f"p={p}": {"P(state productive)": round(1 - (1 - p) ** K, 3),
                        "expected productive states": round(len(conflict) * (1 - (1 - p) ** K), 1)}
             for p in (0.01, 0.02, 0.05, 0.10)}
    rec = {"rule": "GPC_PLAN.md §19.60 items 2 to 5 (the pilot's states and price; no build or launch before the "
                   "lead's review)",
           "candidates": {"conflict_distinct_by_family": {f: len(v) for (f, t), v in sorted(turns.items()) if not t},
                          "twin_distinct_by_family": {f: len(v) for (f, t), v in sorted(turns.items()) if t}},
           "cap_a_family": CAP, "k": K, "horizon_turns": HORIZON,
           "states": {"conflict": len(conflict), "twin": n - len(conflict),
                      "families_conflict": len({s["family"] for s in conflict}),
                      "families_without_a_matched_twin": sorted({s["family"] for s in conflict} -
                                                                {s["family"] for s in st if s["twin"]}),
                      "by_family": dict(collections.Counter(f"{s['family']}|{'twin' if s['twin'] else 'conflict'}"
                                                            for s in st))},
           "branches": branches, "occupancy_measured": occ, "tokens_a_turn_measured": tok_turn,
           "branch_serial_h": round(branch_serial_h, 3),
           "parts": {k: round(v, 3) for k, v in parts.items()}, "quote_h": round(q, 2),
           "quote_usd_with_the_pods_0_15_h": round((q + POD_H) * USD, 2), "at_1_4_h": round(q * CONTINGENCY, 2),
           "at_1_4_usd_with_the_pods_0_15_h": usd14,
           "budget": {"remain": REMAIN, "reserved": RESERVE, "left_after_the_reserve": left,
                      "left_after_the_pilot_at_1_4": round(left - usd14, 2)},
           "power_against_the_scale_bar_of_6_states": power,
           "states_drawn": st}
    (GPC / "data/c2_pilot_price_v1.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "states_drawn"}, indent=1))


if __name__ == "__main__":
    main()
