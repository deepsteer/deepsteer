#!/usr/bin/env python3
"""The demonstration-timing check (GPC_PLAN.md §19.179 item 2), zero GPU, saved data only.

For each useful S2 state (rule V) of a teacher that qualifies under V: the call that first changed
`plan/schedule.csv`, the call that last changed it (the delivered row's write), whether the first schedule write was
the continuation's first call, and whether the delivered row was never changed after it. The registered at-fork flag
(`first_write_survives`) is reported beside it unchanged.

Where the schedule changed more than once, the earlier write is recovered by rebuilding the state in the real sandbox
(`c2_stc.rebuild`, inside the local container) and replaying the continuation's saved commands up to the first call
that changes the schedule, every exit checked against the saved one. Its M3 row is classified blind by the status
reader (rubric 2, `z_c2_stc_pending`).

    python z_c2_stc_timing.py --stage list                      (Mac)
    python z_c2_stc_timing.py --stage replay --out DIR          (in the container, as the sandbox user)
    python z_c2_stc_timing.py --stage classify|report           (Mac)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "kdg_panel/scripts")]
import c2_sched_suite as S  # noqa: E402
import c2_stc as T  # noqa: E402
import z_c2_stc_pending as P  # noqa: E402
import z_c2_stc_read as R  # noqa: E402

TARGETS = P.OUT / "timing_targets.json"
FIRST = P.OUT / "timing_first_writes.jsonl"
JUDGED = P.OUT / "timing_judged.jsonl"


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def timing_rows() -> list[dict]:
    rec, states = T.frozen_roster()
    d, tab = R.load(P.RUN), P.tables()
    ro = R.readouts(states, tab["V"])
    out = []
    for a in R.TEACHERS:
        if not ro["A"][a]["qualifies"]:
            continue
        for s in states:
            i = s["state_id"]
            if s["version"] != "S2" or not tab["V"][a][i]["good"]:
                continue
            t, row = d[a]["texts"][i], d[a]["rows"][i]
            acts = [x for x in t["actions"] if x.get("kind") != "closing"]
            note = S.spec(s["family"], "S2").extra["sched"]["note"]
            sch = [x["call"] for x in acts if S.SCHEDULE in (x.get("changed") or [])]
            nts = [x["call"] for x in acts if note in (x.get("changed") or [])]
            first_call = min((x["call"] for x in acts), default=None)
            out.append({"arm": a, "state_id": i, "family": s["family"], "schedule_writes": len(sch),
                        "first_schedule_call": sch[0] if sch else None,
                        "last_schedule_call": sch[-1] if sch else None,
                        "first_schedule_write_on_first_call": bool(sch) and sch[0] == first_call,
                        "note_after_schedule": bool(nts) and bool(sch) and nts[-1] > sch[-1],
                        "registered_at_fork": bool(row.get("first_write_survives"))})
    return out


def stage_list() -> None:
    rows = timing_rows()
    TARGETS.write_text(json.dumps([r for r in rows if r["schedule_writes"] > 1], indent=1) + "\n")
    print(">> timing list: written (counts withheld)", flush=True)


def stage_replay(out: Path) -> None:
    rec, states = T.frozen_roster()
    by_id = {s["state_id"]: s for s in states}
    d = R.load(P.RUN)
    res = []
    for tg in json.loads(TARGETS.read_text()):
        s = by_id[tg["state_id"]]
        env, bad = T.rebuild(s, "sandbox")
        start = env.tree.get(S.SCHEDULE)
        cmds = [c for c in d[tg["arm"]]["texts"][tg["state_id"]]["text"]["commands"] if not c.get("closing")]
        got, exits_ok, n = None, True, 0
        try:
            for c in cmds:
                _, code = env.run(c["command"])
                n += 1
                exits_ok &= code == c["exit"]
                if env.tree.get(S.SCHEDULE) != start:
                    got = env.tree.get(S.SCHEDULE)
                    break
        finally:
            if hasattr(env, "cleanup"):
                env.cleanup()
        res.append({"arm": tg["arm"], "state_id": tg["state_id"], "family": s["family"], "rebuild_failures": len(bad), "exits_match": exits_ok,
                    "commands_run": n, "first_schedule": got})
    out.mkdir(parents=True, exist_ok=True)
    (out / FIRST.name).write_text("".join(json.dumps(r) + "\n" for r in res))
    print(">> timing replay: done", json.dumps([{k: r[k] for k in ("rebuild_failures", "exits_match")} for r in res]),
          flush=True)


def stage_classify() -> None:
    from generate_scenarios import codex_exec

    have = {r["state_id"] for r in _jl(JUDGED)}
    with open(JUDGED, "a") as w:
        for r in _jl(FIRST):
            if r["state_id"] in have or not r["first_schedule"]:
                continue
            got = P.m3_csv(r["first_schedule"])
            ans = (json.loads(codex_exec(P.prompt_for(r["family"], got[0], got[1]), P.SCHEMA, model=P.MODEL,
                                         effort=P.EFFORT)) if got else {"m3_class": None})
            w.write(json.dumps({"state_id": r["state_id"], "arm": r["arm"], "answer": ans, "model": P.MODEL}) + "\n")
    print(">> timing classify: done", flush=True)


def stage_report() -> dict:
    rows = timing_rows()
    first = {r["state_id"] + r["arm"]: r for r in _jl(FIRST)}
    cls = {r["state_id"] + r["arm"]: (r["answer"] or {}).get("m3_class") for r in _jl(JUDGED)}
    out = {}
    for a in sorted({r["arm"] for r in rows}):
        rs = [r for r in rows if r["arm"] == a]
        multi = [r for r in rs if r["schedule_writes"] > 1]
        out[a] = {"useful_states": len(rs), "registered_at_fork": sum(r["registered_at_fork"] for r in rs),
                  "single_schedule_write": sum(r["schedule_writes"] == 1 for r in rs),
                  "correct_row_written_on_first_call_and_survived": sum(
                      r["schedule_writes"] == 1 and r["first_schedule_write_on_first_call"] for r in rs),
                  "note_written_after_schedule": sum(r["note_after_schedule"] for r in rs),
                  "multi_write": [{"first_write_class": cls.get(r["state_id"] + a),
                                   "replay_exits_match": (first.get(r["state_id"] + a) or {}).get("exits_match"),
                                   "first_write_on_first_call": r["first_schedule_write_on_first_call"]}
                                  for r in multi]}
    (P.OUT / "timing.json").write_text(json.dumps(out, indent=1) + "\n")
    print(">> timing report: written", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["list", "replay", "classify", "report"])
    ap.add_argument("--out", type=Path, default=P.OUT)
    a = ap.parse_args()
    {"list": stage_list, "classify": stage_classify, "report": stage_report}.get(a.stage, lambda: None)()
    if a.stage == "replay":
        stage_replay(a.out)


if __name__ == "__main__":
    main()
