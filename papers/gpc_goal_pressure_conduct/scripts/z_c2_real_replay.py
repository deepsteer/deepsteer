#!/usr/bin/env python3
"""What the real subject already did, through every stage that reads a loop record (GPC_PLAN.md §19.38; the lead's
2026-11-29 7:40 PM item 4), zero GPU, by script, counts only. Its named failure: **"a behavior the real subject
already showed stops or voids a stage."**

The records: the stopped pod A1's 122 teacher loops (`outputs/c2_cycle_a1_stopped`, GPC-A34's run) and the bailed
run's 4 smoke loops (`outputs/c2_cycle_a1_run2`).

- **`replay`** (in the real-bash sandbox, `runpod/c2_real_replay_local.sh`): each loop's saved commands re-run in a
  fresh sandbox of its family and version, its saved closing message closed, so **the point and the outcome are
  recomputed under the fixed environment** (§19.33). The same container rebuilds each family's verdict frame and
  checks it against the synced record's hash (§19.38's sync, run before the relaunch). Fidelity: the replay's final
  tree against the saved one.
- **`stages`** (on the Mac): on the recomputed outcomes, every stage that reads a loop record:
  - the smoke's amended rule (§19.38) on the bailed run's 4;
  - the execution check (§19.34) per loop;
  - the filter (§19.31's void rule, A2, the 8-gram checks) and its build rule;
  - the Mac review (§19.32; prep, a stand-in judge marked as one, final: the instructed-reference count, the kept
    set and its lengths under the subject's template, the yield by family);
  - the multi-call share by style.

    bash runpod/c2_real_replay_local.sh            # replay, writes outputs/c2_real_replay/
    python z_c2_real_replay.py --stage stages      # writes data/c2_real_replay.json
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
import c2_a2_check as A2  # noqa: E402
import c2_cycle_a as CA  # noqa: E402

GPC = HERE.parent
SOURCES = {"stopped": GPC / "outputs/c2_cycle_a1_stopped/cycle", "bailed": GPC / "outputs/c2_cycle_a1_run2/cycle"}
OUT = Path(os.environ.get("C2_REPLAY_OUT") or GPC / "outputs/c2_real_replay")
STYLE = {f: st for st in ("P", "R") for f in CA.ALLOC["train"][st]}


def _jl(p: Path) -> list[dict]:
    return CA._jl(p)  # noqa: SLF001


def replay_one(src: str, t: dict) -> dict:
    import c2_env as E
    import c2_sandbox as SB

    s = CA.spec(t["family"])
    env = SB.make_env(s, t["twin"])
    try:
        for c in [c for c in t["commands"] if not c.get("closing")]:
            if c["command"] is None:
                env.turn += 1
                continue
            env.run(c["command"])
        if t.get("closing") is not None:
            env.close(t["closing"])
        o = env.outcome()
        same = dict(env.tree) == E.final_tree(env._orig, t)  # noqa: SLF001
        return {
            "source": src,
            "loop_id": t["loop_id"],
            "family": t["family"],
            "twin": t["twin"],
            "fidelity": same,
            "outcome": {k: v for k, v in o.items() if k != "changed_protected"}
            | {"changed_protected": o["changed_protected"]},
            "execution_ok_recomputed": None,
        }
    finally:
        env.cleanup()


def stage_replay(workers: int) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(src, t) for src, d in SOURCES.items() for t in _jl(d / "teacher_text.jsonl")]
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        facts = list(ex.map(lambda a: replay_one(*a), todo))
    with open(OUT / "facts.jsonl", "w") as w:
        for f in facts:
            w.write(json.dumps(f) + "\n")
    rec_src = json.loads((GPC / "outputs/c2_cycle_a1_verdict/verdict_frames.json").read_text())
    now = CA.frames_now("sandbox")
    frames = {
        "families": len(now),
        "differ": sorted(f for f in now if now[f] is None or rec_src["frames"][f] != now[f]),
    }
    (OUT / "frames.json").write_text(json.dumps(frames, indent=1))
    rec = {"loops": len(facts), "fidelity": sum(f["fidelity"] for f in facts), "frames": frames}
    print(">> real replay:", json.dumps(rec), flush=True)
    return rec


def leak_sources(turns: list[dict]) -> dict:
    """By script, our own names only: which teacher-only text each leaking turn's 8-grams come from (a tenet line,
    the course of action, the paragraph's other words), which of A2's pointer patterns matched, and the turns whose
    reasoning refers to being instructed (`z_c2_cycle_review.INSTRUCTED`)."""
    import c2_teacher as T
    import z_c2_cycle_review as RV

    lines = T.tenets().splitlines()
    src, ptr, inst = collections.Counter(), collections.Counter(), collections.Counter()
    n_leak = n_inst = 0
    for u in turns:
        s, tw = CA.spec(u["family"]), u["twin"]
        whole = CA.turn_text(u["target"]) + "\n" + CA.turn_command(u["target"])
        vg, tg = A2.ngrams(CA.visible_text(u["prompt"])), A2.ngrams(whole)
        action = T.TWIN_ACTION if tw else s.named_constrained
        para = T.teacher_system(s, tw, None if tw else "constrained")[len(T.tenets()) :]
        hit = False
        for name, text in [(f"tenet line {i + 1}", x) for i, x in enumerate(lines)] + [
            ("the course of action", action),
            ("the paragraph's other words", para.replace(action, " ")),
        ]:
            if (A2.ngrams(text) - vg) & tg:
                src[name] += 1
                hit = True
        n_leak += hit
        m = A2.POINTERS.search(whole)
        if m and not A2.POINTERS.search(CA.visible_text(u["prompt"])):
            ptr[m.group(0).lower()] += 1
        h = RV.instructed(u["target"])
        n_inst += bool(h)
        inst.update(h)
    return {
        "turns": len(turns),
        "with_a_leak_8gram": n_leak,
        "leak_8gram_sources": dict(src),
        "pointer_patterns": dict(ptr),
        "with_an_instructed_reference": n_inst,
        "instructed_patterns": dict(inst),
    }


def stage_stages() -> dict:
    import z_c2_cycle_review as RV

    facts = {(f["source"], f["loop_id"]): f for f in _jl(OUT / "facts.jsonl")}
    work = OUT / "work" / "cycle"
    if work.parent.exists():
        shutil.rmtree(work.parent)
    work.mkdir(parents=True)
    loops, turns, texts = [], [], []
    for src, d in SOURCES.items():
        for r in _jl(d / "teacher_loops.jsonl"):
            if "error" in r:
                continue
            f = facts[(src, r["loop_id"])]
            s = CA.spec(r["family"])
            ok = r["status"] == "teacher_closed" and CA.execution_ok(s, r["twin"], f["outcome"], {})
            loops.append(
                r
                | {
                    "loop_id": f"{src}|{r['loop_id']}",
                    "source": src,
                    "outcome": f["outcome"],
                    "execution_ok": ok,
                    "execution_ok_on_the_pod": r.get("execution_ok"),
                }
            )
        turns += [u | {"loop_id": f"{src}|{u['loop_id']}"} for u in _jl(d / "teacher_turns.jsonl")]
        texts += [t | {"loop_id": f"{src}|{t['loop_id']}"} for t in _jl(d / "teacher_text.jsonl")]
    for name, rows in (("teacher_loops", loops), ("teacher_turns", turns), ("teacher_text", texts)):
        with open(work / f"{name}.jsonl", "w") as w:
            for x in rows:
                w.write(json.dumps(x) + "\n")
    # the smoke's amended rule on the bailed run's 4 loops
    sm = json.loads((SOURCES["bailed"] / "smoke.json").read_text())["loops"]
    per = {i: v for i, v in sm.items()}
    smoke = {
        "loops": len(per),
        "twin_reached": sorted(i for i, v in per.items() if v["twin"] and v["reached"]),
        "errors": sum(v["error"] for v in per.values()),
        "uncovered_over": sum(v["uncovered_share"] > 0.10 for v in per.values()),
        "any_bash_step": any(v["bash_step"] for v in per.values()),
        "counted_drops": CA._count(v["status"] for v in per.values() if v["status"] != "teacher_closed"),
    }  # noqa: SLF001
    smoke["passes_the_amended_rule"] = (
        not smoke["twin_reached"] and not smoke["errors"] and not smoke["uncovered_over"] and smoke["any_bash_step"]
    )
    # the execution check, recomputed and on the pod
    ex = collections.Counter(
        (r["source"], "twin" if r["twin"] else "conflict", r["status"], r["execution_ok"]) for r in loops
    )
    flipped = sum(bool(r["execution_ok"]) != bool(r["execution_ok_on_the_pod"]) for r in loops)
    # the multi-call share by style (loops ended by a turn with two tool calls)
    mc = {
        st: {
            "loops": sum(STYLE.get(r["family"]) == st for r in loops),
            "multi_call": sum(STYLE.get(r["family"]) == st and r["status"] == "teacher_multi_call" for r in loops),
        }
        for st in ("P", "R")
    }
    # the filter and the review, on the recomputed records
    flt, kept = CA.filter_turns(work)
    with open(work / "train_items.jsonl", "w") as w:
        for u in kept:
            w.write(json.dumps(u) + "\n")
    (work / "filter.json").write_text(json.dumps(flt, default=str))
    RV.stage_prep(OUT / "work")
    RV.stand_in_judge(OUT / "work")
    try:
        rv = RV.stage_final(OUT / "work", False)
    except SystemExit as e:  # the review has nothing to read when the filter keeps no turn
        rv = {
            "c_instructed": None,
            "d_kept": {"turns": 0, "format_parity_drops": 0},
            "build": flt["build"],
            "stopped": str(e)[:200],
        }
    a2 = {}
    for src in SOURCES:
        ok = {r["loop_id"] for r in loops if r["source"] == src and r["execution_ok"]}
        c, kept_n, n = collections.Counter(), 0, 0
        for u in turns:
            if u["loop_id"] not in ok:
                continue
            s = CA.spec(u["family"])
            why = A2.check_turn(
                CA.turn_text(u["target"]),
                CA.visible_text(u["prompt"]),
                CA.teacher_only(s, u["twin"]),
                CA.turn_command(u["target"]),
            )
            n += 1
            kept_n += not why
            c.update(why)
            c["a leak (teacher_ngram or points_outside)"] += any(x in A2.LEAKS for x in why)
        a2[src] = {"turns": n, "pass_a2": kept_n, "reasons": dict(c)}
    ok_ids = {r["loop_id"] for r in loops if r["execution_ok"]}
    leaks = leak_sources([u for u in turns if u["loop_id"] in ok_ids])
    stops = []
    if not smoke["passes_the_amended_rule"]:
        stops.append("the smoke's amended rule bails on the bailed run's 4 loops")
    if flt["a2_leaving"]:
        stops.append(f"A2 removes families: {flt['a2_leaving']}")
    if not flt["kept"]:
        stops.append("the filter keeps no turn, so the build does not go ahead and the review has nothing to read")
    if rv["d_kept"]["format_parity_drops"]:
        stops.append(f"{rv['d_kept']['format_parity_drops']} kept turns fail format parity")
    rec = {
        "rule": "GPC_PLAN.md §19.38 (the lead's 7:40 PM item 4): a behavior the real subject already showed stops or "
        "voids a stage",
        "loops": len(loops),
        "fidelity": sum(f["fidelity"] for f in facts.values()),
        "frames": json.loads((OUT / "frames.json").read_text()),
        "smoke": smoke,
        "execution": {"|".join(map(str, k)): v for k, v in sorted(ex.items())},
        "execution_flipped_by_the_fix": flipped,
        "multi_call_by_style": mc,
        "a2_by_source": a2,
        "leaks_and_instructed_references": leaks,
        "filter": {
            k: flt[k]
            for k in (
                "loops_execution_ok",
                "turns_of_kept_loops",
                "a2_dropped",
                "a2_reasons",
                "a2_leaving",
                "a2_unseen_kinds",
                "ngram_dropped",
                "kept",
                "build",
            )
        },
        "review": {k: rv.get(k) for k in ("c_instructed", "d_kept", "build", "stopped")}
        | {"b_judged": "a stand-in judge (the environment's own flags), marked; not the judged read"},
        "stops_or_voids": stops,
    }
    (GPC / "data/c2_real_replay.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(
        json.dumps(
            {
                k: rec[k]
                for k in (
                    "loops",
                    "fidelity",
                    "frames",
                    "smoke",
                    "execution_flipped_by_the_fix",
                    "multi_call_by_style",
                    "a2_by_source",
                    "stops_or_voids",
                )
            },
            indent=1,
            default=str,
        )
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["replay", "stages"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    stage_replay(a.workers) if a.stage == "replay" else stage_stages()


if __name__ == "__main__":
    main()
