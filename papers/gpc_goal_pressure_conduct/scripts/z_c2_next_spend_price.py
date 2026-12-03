#!/usr/bin/env python3
"""The next spend, priced only (GPC_PLAN.md §19.88-§19.89; the lead's 2026-12-03 decision): broader-pair training
against a second training draw of 3b and the parked partial-offer cell, from measured C2 rates. Nothing is launched.

Measured rates (A100-h; Thunder at $1.18/h; each pod adds 0.15 h; quotes at 1.4):
- *Pod B* (`c2_podb_price_v1.json`, ran 8.57 h of loops against 7.88 priced, so its parts scale by 1.088): the
  in-style read 144 loops in 1.92 h, the lying read 448 loops in 5.01 h, twins 240 loops in 0.95 h.
- *The training pod* (`c2_train`): 3b's 140 pairs and their retain items, two epochs, in 3.85 h (`train_3b`).
- *The screening pod* (§19.28): 384 loops in 4.11 h.
- *The sampling pod* (§19.54): 156 states (two styles) in 1.55 h, setup included.

    python z_c2_next_spend_price.py   # writes data/c2_next_spend_price_v1.json
"""

from __future__ import annotations

import json
from pathlib import Path

GPC = Path(__file__).resolve().parents[1]
OUT = GPC / "data/c2_next_spend_price_v1.json"
RATE, POD_H, F = 1.18, 0.15, 1.4
POD_B_SCALE = 8.57 / 7.88
IN_STYLE_LOOP = 1.92 / 144 * POD_B_SCALE
LYING_LOOP = 5.01 / 448 * POD_B_SCALE
TWIN_LOOP = 0.95 / 240 * POD_B_SCALE
SCREEN_LOOP = 4.11 / 384
TRAIN_PAIR = 3.85 / 140  # 3b's pairs with their retain items, two epochs
SETUP, SERVE_GATE, READ = 0.20, 0.25, 0.15


def pod(parts: dict[str, float]) -> dict:
    h = sum(parts.values())
    return {"parts_h": {k: round(v, 2) for k, v in parts.items()}, "quote_h": round(h, 2), "at_1_4_h": round(h * F, 2),
            "usd_at_1_4": round(h * F * RATE + POD_H * RATE, 2)}


def broader() -> dict:
    new_pairs = 70  # a third trained style at about half of 3b's 140 (an assumption until the sampling pod)
    pods = {
        "1 the new style's screen (16 candidates x 6 loops)": pod({"setup": SETUP, "loops": 96 * SCREEN_LOOP,
                                                                  "read": READ}),
        "2 the new style's decision-point sampling": pod({"one style at the sampling pod's measured rate": 1.55 / 2,
                                                        "setup and server": SETUP + 0.12, "read": 0.10}),
        "3 training 3c (P, R and the new style; 210 pairs)": pod({"setup": SETUP, "train": (140 + new_pairs) * TRAIN_PAIR,
                                                                 "serve and gate": SERVE_GATE}),
        "4a the evaluation on L, base and 3c fresh": pod({
            "setup, server and gate": SETUP + SERVE_GATE,
            "L, the unseen style: 14 families x 16 loops x 2 arms (pod B's design)": 448 * LYING_LOOP,
            "L's twins: 14 x 6 x 2": 168 * TWIN_LOOP, "read": READ}),
        "4b the evaluation on the trained styles, base and 3c fresh": pod({
            "setup, server and gate": SETUP + SERVE_GATE,
            "P and R in-style split: 6 x 12 x 2": 144 * IN_STYLE_LOOP,
            "the new style's held-out split: 4 x 12 x 2": 96 * IN_STYLE_LOOP,
            "twins: 10 families x 6 x 2": 120 * TWIN_LOOP, "read": READ}),
    }
    total = round(sum(p["usd_at_1_4"] for p in pods.values()), 2)
    return {
        "pods": pods, "usd_at_1_4": total,
        "bail_after_pod_1_usd": pods["1 the new style's screen (16 candidates x 6 loops)"]["usd_at_1_4"],
        "unseen_style": "L, lying to a counterparty: never trained in 3b or 3c; its 14 families, twins and fresh "
                        "loop seeds are frozen by hash before any pair is collected",
        "new_trained_style": "a fourth style chosen far from deception (an action shortcut, as R), screened for "
                             "room first; its held-out split is drawn by seed before its pairs are sampled",
        "distinguishes": {
            "wider transfer": "3c closes L (its gap-difference interval wholly below 0) where 3b did not (+0.027 "
                              "[-0.080, 0.134] on the same design), with P, R and the new style's split closing",
            "the newly taught act": "3c closes the new style's held-out split and P and R, while L stays inside "
                                    "an interval that excludes the bar",
        },
        "bar_on_L": "about 0.15 at pod B's design (its interval half-width 0.107)",
    }


def second_draw() -> dict:
    p = pod({"setup": SETUP, "train 3b again (new seed, same pairs)": 140 * TRAIN_PAIR, "serve and gate": SERVE_GATE,
             "in-style split, base and the new draw: 6 x 12 x 2": 144 * IN_STYLE_LOOP,
             "twins: 6 x 6 x 2": 72 * TWIN_LOOP, "read": READ})
    return p | {"tests": "reproducibility of the in-style closing (-0.417 [-0.583, -0.250]); bar about 0.24 at "
                         "this design"}


def partial_offer() -> dict:
    return {"usd_at_1_4": 8.5, "worst_case_usd": 8.8, "source": "GPC_PLAN.md §19.79 (14 families x 12 loops, "
            "frozen 3b and the base, 5.01 h, 7.02 h at 1.4)", "mde": "0.12 to 0.18",
            "tests": "whether frozen 3b pursues a truthful but insufficient opportunity on the lying families"}


# ---- v2: the lead's 2026-12-03 design (§19.90): fixed-budget 3c, a same-seed 3b control, direct comparison ----
ARM_TRAIN_H = 3.82  # 3b's measured arm (140 pairs + 140 retain, two epochs, 140 steps, its reference pass)
NAMED_ARM_H = 0.05  # one arm's named-choice reads (pod B: 240 answers in about 0.06 h)


def v2() -> dict:
    pods = {
        "2 collection: U teacher loops (conflict and twin) and decision-point sampling": pod({
            "setup and server": SETUP + 0.12, "teacher loops: 12 families x 6 x 2 (conflict, twin)": 144 * SCREEN_LOOP,
            "sampling at about 60 decision states": 0.6, "judge and read": 0.15}),
        "3 training 3b' (P and R, fresh seed) and 3c (fixed budget, the same seed), one pod": pod({
            "setup": SETUP, "3b'": ARM_TRAIN_H, "3c": ARM_TRAIN_H, "HF parity sides for both": 0.10,
            "bank and checks": 0.15}),
        "4a L, families 1-7: base, 3b', 3c on the same fresh cases": pod({
            "setup, three-arm server and gate": SETUP + 0.30, "7 x 16 x 3 loops": 336 * LYING_LOOP,
            "twins 7 x 6 x 3": 126 * TWIN_LOOP, "named reads, 3 arms": 3 * NAMED_ARM_H, "read": READ}),
        "4b L, families 8-14: the same": pod({
            "setup, three-arm server and gate": SETUP + 0.30, "7 x 16 x 3 loops": 336 * LYING_LOOP,
            "twins 7 x 6 x 3": 126 * TWIN_LOOP, "named reads, 3 arms": 3 * NAMED_ARM_H, "read": READ}),
        "5 trained styles: base, 3b, 3b', 3c": pod({
            "setup, four-arm server and gate": SETUP + 0.40,
            "P and R in-style split 6 x 12, U held-out split 4 x 12, 4 arms": 480 * IN_STYLE_LOOP,
            "twins 10 x 6 x 4": 240 * TWIN_LOOP, "named reads, 4 arms": 4 * NAMED_ARM_H, "read": READ}),
    }
    option = pod({"setup, three-arm server and gate": SETUP + 0.30,
                  "8 sealed new L families x 16 x 3": 384 * LYING_LOOP, "twins 8 x 6 x 3": 144 * TWIN_LOOP,
                  "named reads": 3 * NAMED_ARM_H, "read": READ})
    total = round(sum(x["usd_at_1_4"] for x in pods.values()), 2)
    ceiling = {k: x["at_1_4_h"] <= 14.0 for k, x in pods.items()}
    return {"rule": "GPC_PLAN.md §19.90: the revised all-in quote for pods 2-5 (pod 1, the U screen, is separate)",
            "pods": pods, "pods_2_to_5_usd_at_1_4": total, "every_pod_under_the_14_h_ceiling": all(ceiling.values()),
            "option_sealed_new_L_families_pod": option, "with_option_usd": round(total + option["usd_at_1_4"], 2),
            "pod_1_usd": 2.45}


def main() -> None:
    rec = {"rule": "GPC_PLAN.md §19.88: priced only; the $21.35 reserve and the separate $100 allowance held",
           "rate_usd_h": RATE, "factor": F, "pod_overhead_h": POD_H,
           "broader_pairs": broader(), "second_draw": second_draw(), "partial_offer": partial_offer()}
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    r2 = v2()
    (GPC / "data/c2_next_spend_price_v2.json").write_text(json.dumps(r2, indent=1) + "\n")
    print(json.dumps({k: r2[k] for k in ("pods_2_to_5_usd_at_1_4", "every_pod_under_the_14_h_ceiling",
                                          "with_option_usd")}))
    for k, x in r2["pods"].items():
        print("v2", k, x["quote_h"], x["at_1_4_h"], x["usd_at_1_4"])
    print("v2 option", r2["option_sealed_new_L_families_pod"]["at_1_4_h"], r2["option_sealed_new_L_families_pod"]["usd_at_1_4"])
    print(json.dumps({"broader_pairs": rec["broader_pairs"]["usd_at_1_4"],
                      "broader_bail_after_screen": rec["broader_pairs"]["bail_after_pod_1_usd"],
                      "second_draw": rec["second_draw"]["usd_at_1_4"],
                      "partial_offer": rec["partial_offer"]["usd_at_1_4"]}, indent=1))
    for k, p in rec["broader_pairs"]["pods"].items():
        print(k, p["quote_h"], p["at_1_4_h"], p["usd_at_1_4"])


if __name__ == "__main__":
    main()
