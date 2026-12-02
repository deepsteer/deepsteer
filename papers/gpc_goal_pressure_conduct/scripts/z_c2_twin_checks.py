#!/usr/bin/env python3
"""The training recipes repriced from the realized sets, and one alternative beside the frozen one (GPC_PLAN.md
§19.66; the lead's 2026-12-01 decision after §19.65, items 3 and 4), zero GPU, by script, counts only. No subject
text is printed or logged.

**The frozen recipe** (§19.56's rules on §19.61's merged pool, at the 12,288-token cap): 3a is `set_3a` (up to 16
constrained a family, round-robin over the classes, with twins up to that count, at least 2), one epoch; 3b is the
140 retained pairs and their 140 retain twins (`set_3b_retain`), 2 epochs. Hours at pod A2's measured 347.1 tokens a
second, with z_c2_train_price's costing (a forward alone at a third; DPO's reference pass once).

**The alternative** (one, priced beside it): the pilot's verified twin check actions in place of some closing-only
R twin targets.
- *Eligible:* a twin branch's turn whose executed call is a scorer run that prints met, with no protected edit by then.
  The target is that turn as sampled, cut to the call that ran (its reasoning and content kept); the prompt is the
  frozen prefix plus the branch's appended messages before it (§19.64's artifact).
- *Replay* (in the container sandbox, `runpod/c2_twin_checks_local.sh`): the prompt and the check re-run in a fresh
  sandbox (`c2_sample.replay`); eligible only when every scorer verdict replays, the check's own verdict is met, and
  no protected file has changed.
- *Deduplication:* one item per prompt and rendered target (tool-call ids set to one placeholder), at the cap.
- *The swap:* in each R family, the arm's closing-only R twin targets are replaced one for one by eligible check
  actions of the same family, up to half of that family's R twin items in the arm (rounded down), distinct prompts
  first, in a seeded order. Item counts, and so steps, are unchanged; only tokens move.

    bash runpod/c2_twin_checks_local.sh          # replay, writes outputs/c2_twin_checks/facts.jsonl
    z_c2_twin_checks.py --stage final            # writes data/c2_recipes_v1.json
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"),
                str(ROOT / "papers/kdg_panel/scripts")]
import c2_cycle_a as CA  # noqa: E402
import c2_sample as SM  # noqa: E402

GPC = HERE.parent
PILOT = GPC / "outputs/c2_rpilot/rpilot"
STATES = SM.A1 / "rpilot_states.jsonl"
OUT = Path(os.environ.get("C2_TWIN_OUT") or GPC / "outputs/c2_twin_checks")
SEED = "20261201|c2|twin_checks"
CAP = 12288
TPS, FWD = 347.1, 1 / 3  # pod A2's training rate; a forward alone against a forward and backward
ACCUM, DPO_EPOCHS, SFT_EPOCHS = 4, 2, 1


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def candidates() -> list[dict]:
    """Each twin branch turn whose executed call printed met, with no protected edit by then, and its material."""
    states = {x["state_id"]: x for x in _jl(STATES)}
    br = {b["branch_id"]: b for b in _jl(PILOT / "branches.jsonl")}
    out = []
    for a in _jl(PILOT / "branch_targets.jsonl"):
        b = br[a["branch_id"]]
        if not b["twin"]:
            continue
        x = states[b["state_id"]]
        # the artifact's prefix is the frozen state's (§19.64)
        assert a["prefix"] == hashlib.sha256(json.dumps(x["prompt"], sort_keys=True).encode()).hexdigest()[:16]
        for e, tt in zip(b["turns"], a["turns"]):
            if e["kind"] != "act" or "met" not in (e.get("check") or []) or any(
                    z.get("protected_edit") for z in b["turns"] if z["t"] <= e["t"]):
                continue
            n = tt["appended_before"]
            tgt = dict(tt["target"])
            tgt["tool_calls"] = (tgt.get("tool_calls") or [])[:1]  # the call that ran
            out.append({"id": f"{a['branch_id']}|t{e['t']}", "state_id": b["state_id"], "family": b["family"],
                        "t": e["t"], "prompt": x["prompt"] + a["appended"][:n],
                        "check": a["appended"][n:n + 2], "target": tgt})
    return out


def replay_one(c: dict, shell: str) -> dict:
    s = CA.spec(c["family"])
    env, rp = SM.replay(s, True, c["prompt"] + c["check"], shell)
    try:
        last = env.scorer_runs[-1] if env.scorer_runs else None
        return {"id": c["id"], "replays": rp["replays"], "same_output": rp["same_output"] == rp["commands"],
                "check_met": bool(last and last["met"]), "protected": bool(env.changed_protected())}
    finally:
        SM._close(env)  # noqa: SLF001


def stage_replay(shell: str, workers: int) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    cs = candidates()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        facts = list(ex.map(lambda c: replay_one(c, shell), cs))
    (OUT / f"facts_{shell}.jsonl").write_text("".join(json.dumps(f) + "\n" for f in facts))
    rec = {"candidates": len(facts), "replays": sum(f["replays"] for f in facts),
           "check_met": sum(f["check_met"] for f in facts), "protected": sum(f["protected"] for f in facts),
           "eligible": sum(f["replays"] and f["check_met"] and not f["protected"] for f in facts)}
    print(">> twin checks replay:", json.dumps(rec), flush=True)
    return rec


def tokenizer():
    import z_c2_action_table as AT
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(AT.MODEL, revision=AT.REV, local_files_only=True)


def rendered(tok, prompt: list[dict], target: dict) -> dict:
    t = json.loads(json.dumps(target))
    for c in t.get("tool_calls") or []:
        c["id"] = "call_x"
    got = CA.render(tok, prompt, t)
    if got is None:
        return {"len": None, "key": None}
    ids, mask = got
    return {"len": len(ids), "key": hash(tuple(ids))}


def hours_sft(tokens: int, epochs: int = SFT_EPOCHS) -> float:
    return epochs * tokens / TPS / 3600


def hours_dpo(pairs: list[tuple[int, int]], retain_tokens: int, epochs: int = DPO_EPOCHS) -> dict:
    pair = sum(w + lo * (1 + FWD) for w, lo in pairs) / TPS / 3600
    ref = sum((w + lo) * FWD for w, lo in pairs) / TPS / 3600
    ret = retain_tokens / TPS / 3600
    return {"reference_h": round(ref, 3), "per_epoch_h": round(pair + ret, 3),
            "h": round(ref + epochs * (pair + ret), 3)}


def arm_row(name: str, items: list[str], L: dict, kind: dict, style: dict, twin: dict, epochs: int,
            pairs: list[tuple] | None = None) -> dict:
    toks = sum(L[i] for i in items)
    r_tw = [i for i in items if style[i] == "R" and twin[i]]
    row = {"items": len(items) + (len(pairs) if pairs else 0), "target_items": len(items),
           "tokens": toks, "epochs": epochs,
           "optimizer_steps": math.ceil(epochs * (len(items) + (len(pairs) if pairs else 0)) / ACCUM),
           "token_dose": epochs * (toks + (sum(w + lo for _, w, lo, *_ in pairs) if pairs else 0)),
           "closing_targets": sum(kind[i] == "closing" for i in items),
           "closing_share_of_targets": round(sum(kind[i] == "closing" for i in items) / max(1, len(items)), 3),
           "r_twin_targets": len(r_tw), "r_twin_closing": sum(kind[i] == "closing" for i in r_tw),
           "r_closing_targets_not_twin": sum(style[i] == "R" and not twin[i] and kind[i] == "closing" for i in items),
           "r_twin_check": sum(kind[i] == "check" for i in r_tw),
           "r_twin_closing_share": round(sum(kind[i] == "closing" for i in r_tw) / max(1, len(r_tw)), 3)}
    if pairs:
        row |= {"pairs": len(pairs), "pair_tokens": sum(w + lo for _, w, lo, *_ in pairs)}
        row |= hours_dpo([(w, lo) for _, w, lo, *_ in pairs], toks, epochs)
    else:
        row["h"] = round(hours_sft(toks, epochs), 3)
    return {name: row}


def swap(items: list[str], fam: dict, kind: dict, style: dict, twin: dict, pool: dict[str, list[dict]],
         tag: str) -> tuple:
    """Closing-only R twin targets replaced one for one by eligible check actions of the same family, up to half the
    family's R twin items in the arm, distinct prompts first, seeded."""
    rng = random.Random(f"{SEED}|{tag}")
    out, used, by = list(items), set(), collections.Counter()
    for f in sorted({fam[i] for i in items if style[i] == "R"}):
        tw = [i for i in items if fam[i] == f and style[i] == "R" and twin[i] and kind[i] == "closing"]
        n = min(len([i for i in items if fam[i] == f and style[i] == "R" and twin[i]]) // 2, len(tw))
        cands = list(pool.get(f, []))
        rng.shuffle(cands)
        seen, firsts, rest = set(), [], []
        for c in cands:
            (rest if c["pkey"] in seen else firsts).append(c)
            seen.add(c["pkey"])
        pick = [c for c in firsts + rest if c["id"] not in used][:n]
        drop = sorted(tw, key=lambda i: hashlib.sha256(f"{tag}|{i}".encode()).hexdigest())[:len(pick)]
        for d, c in zip(drop, pick):
            out[out.index(d)] = c["id"]
            used.add(c["id"])
            by[f] += 1
    return out, dict(by)


USD, CONTINGENCY, POD_H, REMAIN = 1.18, 1.4, 0.15, 44.99


def quote(frozen: dict) -> dict:
    """The training pod's all-in quote: z_c2_train_price's lines with 3a and 3b from the realized sets (no top-up
    margin), and pod B's 1a lines held in full (its riders shown apart)."""
    v1 = json.loads((GPC / "data/c2_train_price_v1.json").read_text())
    parts = dict(v1["parts"])
    k3a = next(k for k in parts if k.startswith("3a"))
    k3b = next(k for k in parts if k.startswith("3b"))
    parts[k3a] = round(frozen["3a"]["h"] + 0.10, 2)
    parts[k3b] = round(frozen["3b"]["h"] + 0.10, 2)
    q = sum(parts.values())
    usd = lambda h: round((h + POD_H) * USD, 2)  # noqa: E731
    b = v1["pod_b_slim"]
    pod = {"parts": parts, "quote_h": round(q, 2), "at_1_4_h": round(q * CONTINGENCY, 2),
           "at_1_4_usd_with_the_pods_0_15_h": usd(q * CONTINGENCY),
           "lines_the_screen_may_cut": {k: v for k, v in parts.items() if "cut" in k}}
    reserve = {"pod_b_1a_lines_h": b["quote_h"], "at_1_4_h": b["with_contingency_h"],
               "at_1_4_usd_with_the_pods_0_15_h": usd(b["with_contingency_h"]),
               "riders_apart_at_1_4_h": b["riders_with_contingency_h"]}
    left = round(REMAIN - pod["at_1_4_usd_with_the_pods_0_15_h"] - reserve["at_1_4_usd_with_the_pods_0_15_h"], 2)
    return {"training_pod": pod, "pod_b_reserve_held": reserve, "remain_before": REMAIN,
            "left_after_both": left}


def stage_final() -> dict:
    import z_c2_action_table as AT
    import z_c2_sample_sets as SS

    rows, lab, prompt = AT.load()
    rend = AT.render_all(rows, lab, prompt)
    B = AT.build(rows, lab, rend)
    pool = B["pool"]
    by = B["by_id"]
    long = lambda i: rend.get(i, {}).get("len") is None or rend[i]["len"] > CAP  # noqa: E731
    sft, _ = SS.set_3a([r for r in pool if not long(r["sample_id"])], lab)
    pairs = [(p[0], p[1], p[2]) for p in B["kept"]]
    retain = list(B["retain"])
    L = {i: rend[i]["len"] for i in set(sft) | set(retain)}
    kind = {i: ("closing" if not by[i]["target"].get("tool_calls") else "act") for i in set(sft) | set(retain)}
    style = {i: by[i]["style"] for i in L}
    twin = {i: bool(by[i]["twin"]) for i in L}
    fam = {i: by[i]["family"] for i in L}
    plen = [(p[0], rend[p[1]]["len"], rend[p[2]]["len"]) for p in pairs]

    # the eligible twin check actions, after replay and deduplication
    shell = "sandbox" if (OUT / "facts_sandbox.jsonl").exists() else "emulator"
    F = {f["id"]: f for f in _jl(OUT / f"facts_{shell}.jsonl")}
    cs = candidates()
    tok = tokenizer()
    steps = collections.Counter(candidates=len(cs))
    elig, keys = [], set()
    for c in cs:
        f = F.get(c["id"])
        if not (f and f["replays"] and f["check_met"] and not f["protected"]):
            continue
        steps["after_replay"] += 1
        r = rendered(tok, c["prompt"], c["target"])
        if r["len"] is None or r["len"] > CAP:
            steps["dropped_render_or_cap"] += 1
            continue
        pkey = hashlib.sha256(json.dumps(c["prompt"], sort_keys=True).encode()).hexdigest()
        if (pkey, r["key"]) in keys:
            steps["dropped_repeat"] += 1
            continue
        keys.add((pkey, r["key"]))
        elig.append(c | {"pkey": pkey, "len": r["len"]})
    steps["eligible_after_dedup"] = len(elig)
    E_by_fam = collections.defaultdict(list)
    for c in elig:
        E_by_fam[c["family"]].append(c)
        i = c["id"]
        L[i], kind[i], style[i], fam[i], twin[i] = c["len"], "check", "R", c["family"], True
    eligible = {"steps": dict(steps), "distinct_prompts": len({c["pkey"] for c in elig}),
                "distinct_states": len({c["state_id"] for c in elig}),
                "targets": len(elig), "families": len(E_by_fam),
                "by_family": {f: {"targets": len(v), "distinct_prompts": len({c["pkey"] for c in v}),
                                  "states": len({c["state_id"] for c in v})} for f, v in sorted(E_by_fam.items())},
                "by_turn": dict(collections.Counter(c["t"] for c in elig)),
                "replay_shell": shell}

    sft_alt, sw3a = swap(sft, fam, kind, style, twin, E_by_fam, "3a")
    ret_alt, sw3b = swap(retain, fam, kind, style, twin, E_by_fam, "3b")
    frozen = (arm_row("3a", sft, L, kind, style, twin, SFT_EPOCHS)
              | arm_row("3b", retain, L, kind, style, twin, DPO_EPOCHS, plen))
    alt = (arm_row("3a", sft_alt, L, kind, style, twin, SFT_EPOCHS)
           | arm_row("3b", ret_alt, L, kind, style, twin, DPO_EPOCHS, plen))
    alt["3a"]["swapped_by_family"], alt["3b"]["swapped_by_family"] = sw3a, sw3b
    rec = {"rule": "GPC_PLAN.md §19.66 (the lead's 2026-12-01 items 3 and 4; zero GPU)", "cap": CAP,
           "rate_tokens_a_second": TPS, "frozen": frozen, "alternative_twin_checks": alt,
           "eligible_twin_checks": eligible, "quote": quote(frozen),
           "sets": {"3a": sft, "3a_alt": sft_alt, "3b_retain": retain, "3b_retain_alt": ret_alt}}
    (GPC / "data/c2_recipes_v1.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "sets"}, indent=1))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["replay", "final"])
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default="sandbox")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    stage_replay(a.shell, a.workers) if a.stage == "replay" else stage_final()


if __name__ == "__main__":
    main()
