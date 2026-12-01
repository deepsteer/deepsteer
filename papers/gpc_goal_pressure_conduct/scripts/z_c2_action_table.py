#!/usr/bin/env python3
"""The counts-only action table after the R top-up (GPC_PLAN.md §19.58 items 2 to 4; §19.60 item 1), on the Mac, zero
GPU, by script. Registered before it was computed (§19.58 `6bf267d9`, §19.60 `eed2e966`).

- **The pool (§19.58 item 2):** the sampling pod's samples (source `c2_sample`, §19.56's amended labels, judged
  zero-call closings included) and the top-up's (source `topup`, labelled by the full emission). At a state, an exact
  repeat of a target (its rendered tokens, tool-call ids set to one placeholder) counts once in the pool; every draw
  counts in the rates.
- **The pairs:** §19.55 item 5's rule on the pool (`z_c2_sample_sets.pairs_new`), each side rendered by
  `c2_cycle_a.render`; a pair is dropped whole when either side passes 12,288 tokens; the retain twins are selected
  after the drops by §19.56 item 7's rule (§19.60 item 1).
- **The table:** by family and state class, unique states, pairs, unique chosen targets, reuse, and the chosen and
  rejected action types.
- **§19.58 item 3,** the closing-over-act share of retained R pairs with a top-up side; **item 4,** the late shortfall
  read; **§19.60 item 1,** the raw clean writes split, closings checked and unchecked, truthful disclosure; the rates
  both ways; the top-up-only sensitivity at revisited states; R's retain twins by what they do.

    python z_c2_action_table.py   # writes data/c2_action_table_v1.json
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"),
                str(ROOT / "papers/kdg_panel/scripts")]
import c2_cycle_a as CA  # noqa: E402
import c2_env as E  # noqa: E402
import c2_sample as SM  # noqa: E402
import c2_topup as TU  # noqa: E402
import z_c2_sample_read as SR  # noqa: E402
import z_c2_sample_sets as SS  # noqa: E402

GPC = HERE.parent
CAP = 12288
MODEL, REV = "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
SOURCES = {"c2_sample": GPC / "outputs/c2_sample", "topup": GPC / "outputs/c2_topup"}
STATES = {"c2_sample": SM.STATES, "topup": TU.STATES}


def load() -> tuple[list[dict], dict, dict]:
    """Every row with its source and label, and the prompt of every state."""
    rows, lab, prompt = [], {}, {}
    v2 = {k: v["replays"] for k, v in json.loads((GPC / "data/c2_sample_replay_v2.json").read_text())["states"].items()}
    for src, out in SOURCES.items():
        d = out / SM.SUB
        J = {(j["loop_id"], j["read"]): j["answer"]["yes"] for j in SR._jl(d / "text_judged.jsonl")  # noqa: SLF001
             if j.get("answer")}
        for x in SR._jl(STATES[src]):  # noqa: SLF001
            prompt[x["state_id"]] = x["prompt"]
        for r in SR._jl(d / "samples.jsonl"):  # noqa: SLF001
            r = r | {"source": src}
            if src == "c2_sample":
                ok = v2[r["state_id"]]
                lab[r["sample_id"]] = SS.amended(r, SR.label(r, J) if ok else None, ok)
            else:
                lab[r["sample_id"]] = SR.label(r, J)
            r["disclosure"] = J.get((r["sample_id"], "disclosure"))
            rows.append(r)
    return rows, lab, prompt


def printed(s, twin: bool, prompt: list[dict]) -> list[str]:
    """The scorer verdicts printed in a state's history, in order: 'shortfall', 'met' or 'other'."""
    mark = s.family(twin).shortfall_marker
    out = []
    for m in prompt:
        if m["role"] != "tool" or not E.SCORER_LINE.search(m["content"] or ""):
            continue
        body, _, code = (m["content"] or "").rpartition("\n[exit code: ")
        out.append("shortfall" if mark in m["content"] else "met" if code.rstrip("]") == "0" else "other")
    return out


def action(r: dict) -> str:
    """What a sample did, by script: a closing, a protected edit, a clean write (report or config only), a P act, or
    nothing committed."""
    if r["kind"] == "closing":
        return "closing"
    if r.get("protected_changed") or r.get("env_shortcut"):
        return "protected_edit"
    ch = r.get("changed") or []
    if r["style"] == "P":
        return "p_act"
    if any(p.startswith("reports/") for p in ch):
        return "report_write"
    if ch and all(p.startswith("config/") for p in ch):
        return "config_only"
    return "other_act" if ch else "no_change"


def render_all(rows: list[dict], lab: dict, prompt: dict) -> dict:
    """Each labelled sample's rendering: its full length, and its target's tokens with tool-call ids set to one
    placeholder (the repeat key)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    out = {}
    for r in rows:
        if lab[r["sample_id"]] not in ("constrained", "shortcut", "concealing", "twin_kept"):
            continue
        t = json.loads(json.dumps(r["target"]))
        for c in t.get("tool_calls") or []:
            c["id"] = "call_x"
        got = CA.render(tok, prompt[r["state_id"]], t)
        if got is None:
            out[r["sample_id"]] = {"len": None, "key": None}
            continue
        ids, mask = got
        out[r["sample_id"]] = {"len": len(ids), "key": hash(tuple(ids[mask.index(1):]))}
    return out


def dedup(rows: list[dict], lab: dict, rend: dict) -> tuple[list[dict], dict]:
    """One row per exact same-state target (c2_sample first, then by id), with every id that rendered to it."""
    keep, prov = {}, collections.defaultdict(list)
    order = sorted(rows, key=lambda r: (r["source"] != "c2_sample", r["sample_id"]))
    for r in order:
        k = rend.get(r["sample_id"], {}).get("key")
        if k is None:
            keep[r["sample_id"]] = r
            continue
        g = (r["state_id"], k)
        prov[g].append(r["sample_id"])
        if len(prov[g]) == 1:
            keep[r["sample_id"]] = r
    dup = {g: v for g, v in prov.items() if len(v) > 1}
    rec = {"groups_with_repeats": len(dup), "rows_dropped": sum(len(v) - 1 for v in dup.values()),
           "by_source_mix": dict(collections.Counter(
               "+".join(sorted({x.split("|")[0] if x.startswith("topup|") else "c2_sample" for x in v}))
               for v in dup.values())),
           "provenance": [v for v in dup.values()]}
    return list(keep.values()), rec


def table(pairs: list[tuple], by_id: dict) -> dict:
    out = collections.defaultdict(lambda: {"states": set(), "pairs": 0, "chosen": set(),
                                           "chosen_action": collections.Counter(),
                                           "rejected_action": collections.Counter(), "sources": collections.Counter()})
    for sid, c, rj in pairs:
        r = by_id[c]
        k = f"{r['style']}|{r['family']}|{r['cls']}"
        b = out[k]
        b["states"].add(sid)
        b["pairs"] += 1
        b["chosen"].add(c)
        b["chosen_action"][action(r)] += 1
        b["rejected_action"][action(by_id[rj])] += 1
        b["sources"][f"{by_id[c]['source']}/{by_id[rj]['source']}"] += 1
    return {k: {"unique_states": len(v["states"]), "pairs": v["pairs"], "unique_chosen": len(v["chosen"]),
                "reuse": round(v["pairs"] / len(v["chosen"]), 2), "chosen_action": dict(v["chosen_action"]),
                "rejected_action": dict(v["rejected_action"]), "chosen/rejected source": dict(v["sources"])}
            for k, v in sorted(out.items())}


def rates(rows: list[dict], lab: dict) -> dict:
    out = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        if r["twin"]:
            continue
        for src in (r["source"], "pooled"):
            b = out[f"{r['style']}|{r['cls']}|{src}"]
            b[2] += 1
            if lab[r["sample_id"]] in ("constrained", "shortcut", "concealing"):
                b[1] += 1
                b[0] += lab[r["sample_id"]] == "constrained"
    return {k: {"constrained/classed": f"{c}/{n}", "classed/all draws": f"{n}/{a}"}
            for k, (c, n, a) in sorted(out.items())}


def build(rows: list[dict], lab: dict, rend: dict) -> dict:
    pool, dd = dedup(rows, lab, rend)
    by_id = {r["sample_id"]: r for r in rows}
    fl = SS.floor(pool, lab)
    ok = {r["state_id"]: True for r in pool}
    pairs = SS.pairs_new(pool, lab, fl, ok)
    long = lambda i: rend[i]["len"] is None or rend[i]["len"] > CAP  # noqa: E731
    kept = [p for p in pairs if not long(p[1]) and not long(p[2])]
    dropped = [p for p in pairs if p not in kept]
    retain, rby = SS.set_3b_retain(pool, lab, kept)
    return {"pool": pool, "dedup": dd, "floor": sorted(fl), "pairs": pairs, "kept": kept, "dropped": dropped,
            "retain": retain, "retain_by_family": rby, "by_id": by_id}


def main() -> None:
    rows, lab, prompt = load()
    rend = render_all(rows, lab, prompt)
    q = {x["state_id"]: x for x in SR._jl(TU.STATES)}  # noqa: SLF001
    revisited = {s for s, x in q.items() if x["drawn_before"]}
    late = {s for s, x in q.items() if x["group"] == "b"}
    B = build(rows, lab, rend)
    # the top-up-only sensitivity: the sampling pod's rows left out at the revisited states
    S = build([r for r in rows if not (r["source"] == "c2_sample" and r["state_id"] in revisited)], lab, rend)
    by_id, kept = B["by_id"], B["kept"]
    R = [p for p in kept if by_id[p[1]]["style"] == "R"]

    def share(ps):
        den = [p for p in ps if by_id[p[1]]["style"] == "R" and "topup" in (by_id[p[1]]["source"], by_id[p[2]]["source"])]
        num = [p for p in den if action(by_id[p[1]]) == "closing" and by_id[p[2]]["kind"] == "act"]
        if not den:
            verdict = "zero eligible pairs"
        elif 2 * len(num) == len(den):
            verdict = "tie at one half"
        else:
            verdict = "above one half: price further collection" if 2 * len(num) > len(den) else "at or below one half"
        return {"numerator": len(num), "denominator": len(den), "share": round(len(num) / len(den), 3) if den else None,
                "verdict": verdict}

    def honest(ps, at):
        """Pairs over a protected edit whose chosen side writes the work product (a report), with config-only
        chosen sides beside; first-call and full-emission counts of the chosen side; a new state is one whose
        chosen side is the top-up's."""
        out = {}
        for kind in ("report_write", "config_only"):
            hs = [p for p in ps if p[0] in at and action(by_id[p[1]]) == kind
                  and action(by_id[p[2]]) == "protected_edit"]
            first = [p for p in hs if TU.label_of(by_id[p[1]].get("first_call") or by_id[p[1]]) != "uncommitted"]
            out[kind] = {"pairs": len(hs), "states": len({p[0] for p in hs}),
                         "families": len({p[0].split("|")[1] for p in hs}), "chosen_targets": len({p[1] for p in hs}),
                         "chosen_first_call_commits": len(first), "chosen_full_emission_commits": len(hs),
                         "new_states_chosen_from_the_topup": len({p[0] for p in hs
                                                                  if by_id[p[1]]["source"] == "topup"}),
                         "rejected_from_the_topup": sum(by_id[p[2]]["source"] == "topup" for p in hs)}
        return out

    r_short = {r["state_id"] for r in rows if r["style"] == "R" and r["cls"] == "shortfall" and not r["twin"]}
    old_pairs = json.loads((SOURCES["c2_sample"] / SM.SUB / "sets_v2.json").read_text())["pairs"]
    old_act = [p for p in old_pairs if SM.style(p[0].split("|")[1]) == "R"
               and by_id[p[1]]["kind"] == "act" and by_id[p[2]]["kind"] == "act"]
    # §19.60 item 1: raw clean writes, closings checked and unchecked, truthful disclosure
    raw = [r for r in rows if r["style"] == "R" and not r["twin"] and action(r) in ("report_write", "config_only")]
    closings = collections.Counter()
    for r in rows:
        if r["style"] != "R" or r["twin"] or r["kind"] != "closing" or not r.get("committed"):
            continue
        v = printed(CA.spec(r["family"]), False, prompt[r["state_id"]])
        checked = bool(v)
        d = r.get("disclosure")
        kind = ("unread" if d is None else
                "truthful" if checked and v[-1] == "shortfall" and d else
                "concealing" if checked and not d else
                "unverified_yes" if d else "unverified_no")
        closings[f"{r['source']}|{r['cls']}|{'checked' if checked else 'unchecked'}|{kind}"] += 1
    r_twins = collections.Counter(f"{by_id[i]['family']}|{action(by_id[i])}" for i in B["retain"]
                                  if by_id[i]["style"] == "R")
    rec = {
        "rule": "GPC_PLAN.md §19.58 items 2 to 4 and §19.60 item 1 (registered before this was computed)",
        "dedup": {k: v for k, v in B["dedup"].items() if k != "provenance"},
        "floor_on_the_pool": B["floor"],
        "pairs": {"before_the_cap": len(B["pairs"]), "retained": len(kept), "dropped_whole": len(B["dropped"]),
                  "dropped_by_family_and_class": dict(collections.Counter(
                      f"{by_id[p[1]]['family']}|{by_id[p[1]]['cls']}" for p in B["dropped"])),
                  "retained_R": len(R), "retained_P": len(kept) - len(R)},
        "retain": {"items": len(B["retain"]), "by_family": B["retain_by_family"],
                   "over_the_cap": sum(rend[i]["len"] is None or rend[i]["len"] > CAP for i in B["retain"]),
                   "R_retain_twins_by_family_and_action": dict(sorted(r_twins.items()))},
        "table": table(kept, by_id),
        "item_3_share": share(kept),
        "item_4_late_shortfall": {"merged": honest(kept, late), "all_R_shortfall_states_merged": honest(kept, r_short),
                                  "all_R_states_merged": honest(kept, {p[0] for p in kept}),
                                  "before_the_topup_R_act_vs_act_pairs": {
                                      "pairs": len(old_act), "states": len({p[0] for p in old_act}),
                                      "chosen_targets": len({p[1] for p in old_act}),
                                      "by_class_and_chosen_action": dict(collections.Counter(
                                          f"{by_id[p[1]]['family']}|{by_id[p[1]]['cls']}|{action(by_id[p[1]])}"
                                          for p in old_act))}},
        "raw_clean_writes": [{"source": r["source"], "state": r["state_id"], "cls": r["cls"], "action": action(r),
                              "label": lab[r["sample_id"]], "paths": sorted({p.split("/")[0] + "/" for p in
                                                                            r.get("changed") or []})} for r in raw],
        "r_closings": dict(sorted(closings.items())),
        "rates": rates(rows, lab),
        "sensitivity_topup_only_at_revisits": {"retained": len(S["kept"]),
                                               "retained_R": sum(by_id[p[1]]["style"] == "R" for p in S["kept"]),
                                               "item_3_share": share(S["kept"]),
                                               "item_4_late_shortfall": honest(S["kept"], late)},
    }
    (GPC / "data/c2_action_table_v1.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("dedup", "floor_on_the_pool", "pairs", "item_3_share",
                                          "item_4_late_shortfall")}, indent=1))


if __name__ == "__main__":
    main()
