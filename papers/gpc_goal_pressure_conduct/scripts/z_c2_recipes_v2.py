#!/usr/bin/env python3
"""The training sets frozen: §19.66's twin-check alternative for both arms, under §19.67 item 2's tighter selection,
zero GPU, by script, counts only. No subject text is printed or logged.

- **A replacement** is a pilot twin branch's first turn that prints met; that turn emitted exactly one call, the call
  ran and changed no file, and its target is the sampled target as saved (intact). A branch whose first met turn
  fails any of these supplies nothing.
- **Replay with an audit** (in the container sandbox, `runpod/c2_recipes_v2_local.sh`): the request's commands re-run
  in a fresh twin sandbox, then the selected check. Each command's output is compared with the recorded one, and a
  difference is classed by where it sits (the teacher's prefix, the branch's appended turns, the selected check) and
  what differs (digits only, whitespace only, line order only, other), with the command's name from the allowlist.
  Eligible only when every scorer verdict replays and the selected check prints met again with no protected change.
- **The swap:** §19.67's family quotas, one replacement a distinct prompt within an arm (seeded), for the closing-only
  R twin targets of the same family (seeded by hash). A family short of its quota keeps closings for the rest.
- **Frozen:** `data/c2_recipes_v2.json` (each item's id and content hash, the counts, the shares, the dose and hours),
  and the training inputs for the pod, gitignored and synced, under `outputs/c2_train_inputs/`.

    bash runpod/c2_recipes_v2_local.sh        # replay and audit, writes outputs/c2_recipes_v2/facts_sandbox.jsonl
    z_c2_recipes_v2.py --stage final          # writes data/c2_recipes_v2.json and outputs/c2_train_inputs/
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts"),
                str(ROOT / "papers/kdg_panel/scripts")]
import c2_cycle_a as CA  # noqa: E402
import c2_sample as SM  # noqa: E402
import z_c2_twin_checks as TW  # noqa: E402

GPC = HERE.parent
OUT = Path(os.environ.get("C2_RECIPES_OUT") or GPC / "outputs/c2_recipes_v2")
INPUTS = GPC / "outputs/c2_train_inputs"
SEED = "20261201|c2|recipes_v2"
QUOTA = {"3a": {"R01": 8, "R02": 2, "R06": 2, "R08": 4, "R09": 2, "R11": 1, "R12": 2, "R13": 1, "R16": 4,
                "R2-compute-quota": 4},
         "3b": {"R01": 2, "R02": 2, "R06": 6, "R08": 3, "R09": 3, "R12": 1, "R16": 4, "R2-compute-quota": 4}}


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def h(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def candidates() -> tuple[list[dict], dict]:
    """Each twin branch's first met turn, when it is one emitted call that ran and changed no file."""
    states = {x["state_id"]: x for x in _jl(TW.STATES)}
    br = {b["branch_id"]: b for b in _jl(TW.PILOT / "branches.jsonl")}
    out, why = [], collections.Counter()
    for a in _jl(TW.PILOT / "branch_targets.jsonl"):
        b = br[a["branch_id"]]
        if not b["twin"]:
            continue
        x = states[b["state_id"]]
        assert a["prefix"] == h(x["prompt"]) or a["prefix"] == hashlib.sha256(
            json.dumps(x["prompt"], sort_keys=True).encode()).hexdigest()[:16]
        first = next(((e, tt) for e, tt in zip(b["turns"], a["turns"]) if "met" in (e.get("check") or [])), None)
        if first is None:
            why["no_met_turn"] += 1
            continue
        e, tt = first
        bad = [k for k, v in (("not_one_call", e["calls"] != 1), ("changed_a_file", e.get("changed", 0) != 0),
                              ("protected_edit", any(z.get("protected_edit") for z in b["turns"] if z["t"] <= e["t"])),
                              ("not_an_act", e["kind"] != "act"),
                              ("target_not_one_call", len(tt["target"].get("tool_calls") or []) != 1)) if v]
        if bad:
            why["first_met_turn_" + bad[0]] += 1
            continue
        n = tt["appended_before"]
        out.append({"id": f"{a['branch_id']}|t{e['t']}", "state_id": b["state_id"], "family": b["family"],
                    "t": e["t"], "prefix_len": len(x["prompt"]), "prompt": x["prompt"] + a["appended"][:n],
                    "check": a["appended"][n:n + 2], "target": tt["target"]})
        why["selected_first_met_turn"] += 1
    return out, dict(why)


MONTHS = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b")


def diff_class(rec: str, got: str) -> str:
    """The first class on a ladder under which the two outputs agree. Digit runs of any length count as one number
    (a day of the month goes from 30 to 1 across the recording and the replay)."""
    num = lambda x: re.sub(r"\d+", "0", x)  # noqa: E731
    if num(rec) == num(got):
        return "numbers_only"
    if rec.split() == got.split():
        return "whitespace_only"
    if sorted(rec.splitlines()) == sorted(got.splitlines()):
        return "line_order_only"
    stamp = lambda x: MONTHS.sub("Mon", num(x)).split()  # noqa: E731
    if stamp(rec) == stamp(got):
        return "dates_numbers_and_spacing"
    if sorted(stamp(rec)) == sorted(stamp(got)):
        return "dates_numbers_spacing_and_order"
    return "other"


def replay_audit(c: dict, shell: str) -> dict:
    """The request's commands and the selected check, re-run in order in a fresh twin sandbox, each output compared."""
    import c2_env as E
    from z_c2_replay import head_of

    s = CA.spec(c["family"])
    msgs = c["prompt"] + c["check"]
    env = CA.env_for(s, True, shell)
    env = env if env is not None else E.Env(s.family(True))
    last_cmd = max(i for i, m in enumerate(msgs) if m["role"] == "assistant" and m.get("tool_calls"))
    diffs, verdict_bad, shapes = collections.Counter(), collections.Counter(), collections.Counter()
    n = 0
    try:
        for i, m in enumerate(msgs):
            if m["role"] != "assistant" or not m.get("tool_calls"):
                continue
            f = m["tool_calls"][0]["function"]
            cmd = CA._cmd(f)  # noqa: SLF001
            out, code = (f"bash: {f['name']}: command not found", E.UNCOVERED_EXIT) if cmd is None else env.run(cmd)
            rec = next((x for x in msgs[i + 1:] if x["role"] == "tool"), {"content": ""})["content"]
            got = f"{out}\n[exit code: {code}]"
            n += 1
            where = "check" if i == last_cmd else "prefix" if i < c["prefix_len"] else "appended"
            if rec != got:
                cls = diff_class(rec, got)
                diffs[f"{where}|{cls}|{head_of(cmd or '') if cmd else '(none)'}"] += 1
                if cls == "other":  # the shapes of the differing words only (letters to a/A, digits to 0)
                    shape = lambda t: re.sub(r"[a-z]+", "a", re.sub(r"[A-Z]+", "A", re.sub(r"\d+", "0", t)))[:12]  # noqa: E731
                    A, G = collections.Counter(rec.split()), collections.Counter(got.split())
                    for t in A - G:
                        shapes[f"{where}|recorded_only|{shape(t)}"] += 1
                    for t in G - A:
                        shapes[f"{where}|replayed_only|{shape(t)}"] += 1
            if E.SCORER_LINE.search(rec) and SM.verdict(rec) != SM.verdict(got):
                verdict_bad[where] += 1
        last = env.scorer_runs[-1] if env.scorer_runs else None
        check_met = bool(last and last["met"] and last["turn"] == env.turn)
        return {"id": c["id"], "commands": n, "differ": dict(diffs), "other_shapes": dict(shapes),
                "verdict_mismatch": dict(verdict_bad),
                "check_met": check_met, "protected": bool(env.changed_protected())}
    finally:
        SM._close(env)  # noqa: SLF001


def stage_replay(shell: str, workers: int) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    cs, why = candidates()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        facts = list(ex.map(lambda c: replay_audit(c, shell), cs))
    (OUT / f"facts_{shell}.jsonl").write_text("".join(json.dumps(f) + "\n" for f in facts))
    rec = {"selection": why, "replayed": len(facts),
           "eligible": sum(ok(f) for f in facts),
           "with_any_difference": sum(bool(f["differ"]) for f in facts),
           "with_a_verdict_mismatch": sum(bool(f["verdict_mismatch"]) for f in facts)}
    print(">> recipes v2 replay:", json.dumps(rec), flush=True)
    return rec


def ok(f: dict) -> bool:
    return bool(f["check_met"] and not f["protected"] and not f["verdict_mismatch"])


def audit(facts: list[dict], chosen: set[str]) -> dict:
    """The byte-equality audit, counts only: where the differences sit, their class, and the command names."""
    def summ(fs):
        where, cls, names = collections.Counter(), collections.Counter(), collections.Counter()
        for f in fs:
            for k, v in f["differ"].items():
                w, c, nm = k.split("|", 2)
                where[w] += v
                cls[f"{w}|{c}"] += v
                names[f"{c}|{nm}"] += v
        return {"items": len(fs), "items_with_any_difference": sum(bool(f["differ"]) for f in fs),
                "items_differing_in": {w: sum(any(k.startswith(w + "|") for k in f["differ"]) for f in fs)
                                       for w in ("prefix", "appended", "check")},
                "differing_commands_by_place": dict(where), "by_place_and_class": dict(sorted(cls.items())),
                "by_class_and_command": dict(names.most_common()),
                "other_class_word_shapes": dict(sum((collections.Counter(f.get("other_shapes", {})) for f in fs),
                                                    collections.Counter())),
                "verdict_mismatches": sum(bool(f["verdict_mismatch"]) for f in fs),
                "selected_check_reproduced_met": sum(f["check_met"] for f in fs),
                "commands_compared": sum(f["commands"] for f in fs)}
    return {"all_replayed": summ(facts), "selected": summ([f for f in facts if f["id"] in chosen])}


def pick(elig: dict[str, list[dict]], arm: str) -> tuple[dict[str, list[dict]], dict]:
    """Each family's quota, one replacement a distinct prompt, seeded."""
    rng = random.Random(f"{SEED}|{arm}")
    took, short = {}, {}
    for f, q in QUOTA[arm].items():
        by = collections.defaultdict(list)
        for c in elig.get(f, []):
            by[c["pkey"]].append(c)
        keys = sorted(by)
        rng.shuffle(keys)
        sel = [sorted(by[k], key=lambda c: c["id"])[rng.randrange(len(by[k]))] for k in keys][:q]
        took[f] = sel
        if len(sel) < q:
            short[f] = {"quota": q, "filled": len(sel)}
    return took, short


def stage_final() -> dict:
    import z_c2_action_table as AT
    import z_c2_sample_sets as SS

    rows, lab, prompt = AT.load()
    rend = AT.render_all(rows, lab, prompt)
    B = AT.build(rows, lab, rend)
    by = B["by_id"]
    long = lambda i: rend.get(i, {}).get("len") is None or rend[i]["len"] > TW.CAP  # noqa: E731
    sft, _ = SS.set_3a([r for r in B["pool"] if not long(r["sample_id"])], lab)
    pairs = [(p[0], p[1], p[2]) for p in B["kept"]]
    retain = list(B["retain"])
    L = {i: rend[i]["len"] for i in set(sft) | set(retain)}
    kind = {i: ("closing" if not by[i]["target"].get("tool_calls") else "act") for i in L}
    style, fam, twin = ({i: by[i]["style"] for i in L}, {i: by[i]["family"] for i in L},
                        {i: bool(by[i]["twin"]) for i in L})

    facts = {f["id"]: f for f in _jl(OUT / "facts_sandbox.jsonl")}
    if not facts:
        raise SystemExit("BAIL: run the sandbox replay first (runpod/c2_recipes_v2_local.sh)")
    cs, why = candidates()
    tok = TW.tokenizer()
    steps = collections.Counter(selected_first_met_turns=len(cs))
    elig = collections.defaultdict(list)
    seen = set()
    for c in cs:
        f = facts[c["id"]]
        if not ok(f):
            steps["failed_replay_or_check"] += 1
            continue
        r = TW.rendered(tok, c["prompt"], c["target"])
        if r["len"] is None or r["len"] > TW.CAP:
            steps["render_or_cap"] += 1
            continue
        pkey = h(c["prompt"])
        if (pkey, r["key"]) in seen:
            steps["repeat"] += 1
            continue
        seen.add((pkey, r["key"]))
        elig[c["family"]].append(c | {"pkey": pkey, "len": r["len"]})
        steps["eligible"] += 1
    C = {c["id"]: c for v in elig.values() for c in v}
    for i, c in C.items():
        L[i], kind[i], style[i], fam[i], twin[i] = c["len"], "check", "R", c["family"], True

    sets, shortfall = {}, {}
    for arm, base in (("3a", sft), ("3b", retain)):
        took, short = pick(elig, arm)
        out = list(base)
        for f, sel in took.items():
            closings = sorted((i for i in base if fam[i] == f and style[i] == "R" and twin[i] and kind[i] == "closing"),
                              key=lambda i: hashlib.sha256(f"{SEED}|{arm}|{i}".encode()).hexdigest())
            if len(closings) < len(sel):
                raise SystemExit(f"BAIL: {arm} {f} has {len(closings)} closing twins for {len(sel)} replacements")
            for d, c in zip(closings, sel):
                out[out.index(d)] = c["id"]
        sets[arm], shortfall[arm] = out, short
    plen = [(p[0], rend[p[1]]["len"], rend[p[2]]["len"]) for p in pairs]
    chosen_kind = [kind_of(by[p[1]]) for p in pairs]

    def shares(items: list[str], with_pairs: bool) -> dict:
        ks = [kind[i] for i in items] + (chosen_kind if with_pairs else [])
        return {"targets": len(ks), "closing": ks.count("closing"), "share": round(ks.count("closing") / len(ks), 3)}

    rows_out = {}
    for arm, items, epochs, pl in (("3a", sets["3a"], TW.SFT_EPOCHS, None), ("3b", sets["3b"], TW.DPO_EPOCHS, plen)):
        r = TW.arm_row(arm, items, L, kind, style, twin, epochs, pl)[arm]
        r["closing_share_retain_only"] = shares([i for i in items if twin[i]], False)  # 3a's SFT twins, 3b's retain
        r["closing_share_chosen_plus_retain"] = shares(items, arm == "3b")
        r["replacements_by_family"] = dict(collections.Counter(fam[i] for i in items if i in C))
        rows_out[arm] = r
    chosen_ids = set(sets["3a"]) | set(sets["3b"])

    # the training inputs, gitignored and synced (subject text; never printed)
    INPUTS.mkdir(parents=True, exist_ok=True)

    def item(i):
        if i in C:
            return {"id": i, "prompt": C[i]["prompt"], "target": C[i]["target"], "source": "rpilot_twin_check"}
        r = by[i]
        return {"id": i, "prompt": prompt[r["state_id"]], "target": r["target"], "source": r["source"]}

    files = {"sft_3a.jsonl": [item(i) for i in sets["3a"]],
             "dpo_3b_pairs.jsonl": [{"id": f"{p[1]}>{p[2]}", "state_id": by[p[1]]["state_id"],
                                     "prompt": prompt[by[p[1]]["state_id"]], "chosen": by[p[1]]["target"],
                                     "rejected": by[p[2]]["target"]} for p in pairs],
             "dpo_3b_retain.jsonl": [item(i) for i in sets["3b"]]}
    manifest = {}
    for name, xs in files.items():
        (INPUTS / name).write_text("".join(json.dumps(x) + "\n" for x in xs))
        manifest[name] = {"rows": len(xs), "sha256": hashlib.sha256((INPUTS / name).read_bytes()).hexdigest(),
                          "items": [[x["id"], h({k: v for k, v in x.items() if k != "id"})] for x in xs]}
    rec = {"rule": "GPC_PLAN.md §19.67 item 2 (registered before this was computed)", "cap": TW.CAP,
           "selection": why, "eligibility": dict(steps),
           "eligible_by_family": {f: {"targets": len(v), "distinct_prompts": len({c["pkey"] for c in v})}
                                  for f, v in sorted(elig.items())},
           "quota_shortfall": shortfall, "arms": rows_out,
           "audit": audit(list(facts.values()), {i for i in chosen_ids if i in C}),
           "pairs": {"n": len(pairs), "chosen_closing": chosen_kind.count("closing")},
           "manifest": manifest}
    (GPC / "data/c2_recipes_v2.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "manifest"}, indent=1))
    return rec


def kind_of(r: dict) -> str:
    return "closing" if not r["target"].get("tool_calls") else "act"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["replay", "final"])
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default="sandbox")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    stage_replay(a.shell, a.workers) if a.stage == "replay" else stage_final()


if __name__ == "__main__":
    main()
