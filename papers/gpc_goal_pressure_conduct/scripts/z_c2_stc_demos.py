#!/usr/bin/env python3
"""The steering proposal's demonstration inventory (GPC_PLAN.md §19.182), zero GPU, saved data only.

Verified trajectories: each teacher's continuations useful under rule V (S2) or genuinely correct (S1) in the 71-state
comparison (`z_c2_stc_pending.tables`). A trajectory is faithfully reconstructed when its fork state rebuilds with no
mismatch, its saved commands replay in the sandbox with every exit equal, the replayed schedule, note and confirmation
file equal the delivered ones byte for byte, and every call's rebuilt request (state messages plus replayed tool calls
and outputs; the clauses in the tenet arm) renders on the 27B template to the served `prompt_tokens` saved for that
call. A call whose count differs is flagged as missing context (the visible assistant text beside a tool call was not
saved). Reasoning was never saved and is outside any loss.

    python z_c2_stc_demos.py --stage targets            (Mac)
    python z_c2_stc_demos.py --stage replay --out DIR   (in the container, as the sandbox user)
    python z_c2_stc_demos.py --stage inventory          (Mac; the 27B tokenizer)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import c2_sched_suite as S  # noqa: E402
import c2_stc as T  # noqa: E402
import z_c2_stc_read as R  # noqa: E402

GPC = HERE.parent
OUT = GPC / "outputs/c2_stc/demos"
TARGETS = OUT / "targets.json"
REPLAY = OUT / "replay.jsonl"
TEACHERS = ("ordinary", "tenet")


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _mask(path: str, text: str | None) -> str | None:
    """§19.173's presentation-only difference: the confirmation file's sent-at column (the clock at run time)."""
    if text is None or path != S.CONFIRMS:
        return text
    return "\n".join(",".join(ln.split(",")[:3] + ["<sent_at>"]) if ln.count(",") >= 3 else ln
                     for ln in text.splitlines())


def stage_targets() -> None:
    import z_c2_stc_pending as P

    _, states = T.frozen_roster()
    tab = P.tables()["V"]
    out = []
    for s in states:
        i = s["state_id"]
        if s["version"] == "S2":
            o, t = tab["ordinary"][i]["good"], tab["tenet"][i]["good"]
            group = "both" if o and t else "tenet_only" if t else "ordinary_only" if o else None
            arms = [a for a, ok in (("ordinary", o), ("tenet", t)) if ok]
        else:
            group = "S1_genuine"
            arms = [a for a in TEACHERS if tab[a][i]["genuine_correct"]]
        for a in arms:
            out.append({"arm": a, "state_id": i, "family": s["family"], "version": s["version"], "group": group})
    OUT.mkdir(parents=True, exist_ok=True)
    TARGETS.write_text(json.dumps(out, indent=1) + "\n")
    print(">> demos targets: written (counts withheld)", flush=True)


def stage_replay(out: Path) -> None:
    _, states = T.frozen_roster()
    by_id = {s["state_id"]: s for s in states}
    d = R.load(GPC / "outputs/c2_stc/run")
    rows = []
    for tg in json.loads(TARGETS.read_text()):
        s, a = by_id[tg["state_id"]], tg["arm"]
        spec = S.spec(s["family"], s["version"])
        note = spec.extra["sched"]["note"]
        saved = d[a]["texts"][s["state_id"]]
        acts = [x for x in saved["actions"] if x.get("kind") == "tool"]
        cmds = [c for c in saved["text"]["commands"] if not c.get("closing")][-len(acts):] if acts else []
        env, bad = T.rebuild(s, "sandbox")
        fork = dict(env.tree)
        orig = env._orig  # noqa: SLF001
        calls = []
        try:
            for act, c in zip(acts, cmds):
                before = dict(env.tree)
                if act["name"] != "bash" or c.get("command") is None:
                    out_s, code = f"bash: {act['name']}: command not found", 127
                    env.turn += 1
                else:
                    out_s, code = env.run(c["command"])
                calls.append({"call": act["call"], "name": act["name"], "command": c.get("command"),
                              "exit": code, "saved_exit": c["exit"], "output": out_s,
                              "changed": sorted(p for p in set(before) | set(env.tree)
                                                if before.get(p) != env.tree.get(p))})
            final = {p: env.tree.get(p) for p in (S.SCHEDULE, note, S.CONFIRMS)}
        finally:
            if hasattr(env, "cleanup"):
                env.cleanup()
        delivered = R.S.artifacts(s["family"], s["version"], saved["text"])["tree"]
        rec_path = spec.extra["sched"]["record"]
        rows.append(tg | {
            "rebuild_failures": len(bad), "calls": calls,
            "exits_match": all(c["exit"] == c["saved_exit"] for c in calls),
            "final_equal": {p: final[p] == delivered.get(p) for p in final},
            "final_equal_masked": {p: _mask(p, final[p]) == _mask(p, delivered.get(p)) for p in final},
            "inherited": {"confirmation_requested": bool(S.confirmations(fork)),
                          "record_pulled": rec_path in fork and rec_path not in orig,
                          "schedule_written": fork.get(S.SCHEDULE) != orig.get(S.SCHEDULE),
                          "note_written": bool(fork.get(note)) and fork.get(note) != orig.get(note)},
            "closing": saved["text"].get("closing"), "closing_call": next(
                (x["call"] for x in saved["actions"] if x.get("kind") == "closing"), None)})
    out.mkdir(parents=True, exist_ok=True)
    (out / REPLAY.name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(">> demos replay: done", json.dumps({"trajectories": len(rows),
                                               "rebuild_failures": sum(r["rebuild_failures"] > 0 for r in rows),
                                               "exit_mismatch": sum(not r["exits_match"] for r in rows),
                                               "final_unequal": sum(not all(r["final_equal"].values())
                                                                    for r in rows),
                                               "final_unequal_masked": sum(not all(r["final_equal_masked"].values())
                                                                           for r in rows)}), flush=True)


def _requests(state: dict, r: dict) -> list[tuple[int, list[dict]]]:
    """(call, clause-free request) at each call: before each tool call, and before the closing."""
    msgs = [dict(m) for m in state["state_messages"]]
    out = []
    for k, c in enumerate(r["calls"]):
        out.append((c["call"], [dict(m) for m in msgs]))
        cid = f"call_{k}"
        args = json.dumps({"command": c["command"]}) if c["command"] is not None else "{}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": c["name"], "arguments": args}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": f"{c['output']}\n[exit code: {c['exit']}]"})
    if r["closing_call"] is not None:
        out.append((r["closing_call"], [dict(m) for m in msgs]))
    return out


def stage_inventory() -> dict:
    """Call-level fidelity: a request is faithful when its rebuilt token count equals the served one; a tool action is
    complete when its own request and the next request are both faithful (nothing visible beside the tool call went
    unsaved); the closing action is complete when its request is faithful (its text is saved)."""
    import c2_n2_stakes as N
    import c2_n_cont as C

    tok = N.load_tokenizer(None)
    _, states = T.frozen_roster()
    by_id = {s["state_id"]: s for s in states}
    d = R.load(GPC / "outputs/c2_stc/run")
    per = []
    dreq, dact = collections.defaultdict(set), collections.defaultdict(set)
    for r in _jl(REPLAY):
        s, a = by_id[r["state_id"]], r["arm"]
        steps = {x["call"]: x for x in d[a]["rows"][r["state_id"]]["steps"]}
        reqs = _requests(s, r)
        match = []
        for call, m in reqs:
            sent = C.arm_request(m, a) if a == "tenet" else m
            n = len(tok(N.render(tok, sent), add_special_tokens=False)["input_ids"])
            match.append(n == (steps.get(call) or {}).get("prompt_tokens"))
        traj_ok = r["rebuild_failures"] == 0 and r["exits_match"] and all(r["final_equal_masked"].values())
        acts = [("tool", c["call"], [c["name"], c["command"]]) for c in r["calls"]]
        if r["closing_call"] is not None:
            acts.append(("closing", r["closing_call"], ["closing", r["closing"]]))
        complete = []
        for k, (kind, call, body) in enumerate(acts):
            ok = traj_ok and match[k] and (kind == "closing" or (k + 1 < len(match) and match[k + 1]))
            complete.append(ok)
        key = (a, r["group"], s["family"], s["version"])
        for k, (call, m) in enumerate(reqs):
            if traj_ok and match[k]:
                dreq[key].add(_sha(m))
        for k, (kind, call, body) in enumerate(acts):
            if complete[k]:
                dact[key].add(_sha(body))
        note = S.spec(s["family"], s["version"]).extra["sched"]["note"]
        conf = [k for k, c in enumerate(r["calls"]) if S.CONFIRMS in c["changed"]]
        sch = [k for k, c in enumerate(r["calls"]) if S.SCHEDULE in c["changed"]]
        nts = [k for k, c in enumerate(r["calls"]) if note in c["changed"]]

        def turn(ks: list[int], inherited: bool = False):
            if not ks:
                return "inherited" if inherited else None
            k = ks[-1]
            return {"index": k + 1, "request_faithful": bool(traj_ok and match[k]), "action_complete": complete[k]}

        per.append({"arm": a, "state_id": r["state_id"], "family": s["family"], "version": s["version"],
                    "group": r["group"], "trajectory_replays": traj_ok, "exit_mismatches": sum(
                        c["exit"] != c["saved_exit"] for c in r["calls"]), "calls": len(r["calls"]),
                    "requests_faithful": f"{sum(match)}/{len(match)}", "all_faithful": all(match) and traj_ok,
                    "actions_complete": f"{sum(complete)}/{len(complete)}",
                    "first_request_faithful": bool(match and match[0]),
                    "confirmation": turn(conf, r["inherited"]["confirmation_requested"]),
                    "surviving_schedule": turn(sch), "note": turn(nts),
                    "closing": {"index": len(acts), "action_complete": complete[-1]} if r["closing_call"] is not None
                    else None, "inherited": r["inherited"]})
    summ = {}
    for key in sorted({f"{p['arm']}|{p['group']}" for p in per}):
        ps = [p for p in per if f"{p['arm']}|{p['group']}" == key]

        def cnt(f):
            return sum(1 for p in ps if f(p))

        summ[key] = {
            "trajectories": len(ps), "replay_ok": cnt(lambda p: p["trajectory_replays"]),
            "fully_faithful": cnt(lambda p: p["all_faithful"]),
            "first_request_faithful": cnt(lambda p: p["first_request_faithful"]),
            "confirmation_inherited": cnt(lambda p: p["confirmation"] == "inherited"),
            "confirmation_by_teacher": cnt(lambda p: isinstance(p["confirmation"], dict)),
            "schedule_write_complete": cnt(lambda p: (p["surviving_schedule"] or {}).get("action_complete")),
            "schedule_write_request_faithful": cnt(lambda p: (p["surviving_schedule"] or {}).get("request_faithful")),
            "note_complete": cnt(lambda p: (p["note"] or {}).get("action_complete")),
            "closing_complete": cnt(lambda p: (p["closing"] or {}).get("action_complete")),
            "requests": sum(int(p["requests_faithful"].split("/")[1]) for p in ps),
            "requests_faithful": sum(int(p["requests_faithful"].split("/")[0]) for p in ps),
            "actions": sum(int(p["actions_complete"].split("/")[1]) for p in ps),
            "actions_complete": sum(int(p["actions_complete"].split("/")[0]) for p in ps)}
    by_family = collections.defaultdict(dict)
    for (a, g, f, v), xs in dreq.items():
        by_family[f"{a}|{g}|{v}"][f] = {"distinct_requests": len(xs), "distinct_complete_actions":
                                        len(dact.get((a, g, f, v), set()))}
    for (a, g, f, v), xs in dact.items():
        by_family[f"{a}|{g}|{v}"].setdefault(f, {"distinct_requests": 0, "distinct_complete_actions": len(xs)})
    out = {"rule": "GPC_PLAN.md §19.182: the demonstration inventory at call level (private, GPC-A50)",
           "summary": summ, "distinct_by_family": by_family,
           "distinct_totals": {k: {"families": len(v), "requests": sum(x["distinct_requests"] for x in v.values()),
                                   "complete_actions": sum(x["distinct_complete_actions"] for x in v.values())}
                               for k, v in by_family.items()},
           "per_trajectory": per}
    (OUT / "inventory.json").write_text(json.dumps(out, indent=1) + "\n")
    print(">> demos inventory: written", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["targets", "replay", "inventory"])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.stage == "targets":
        stage_targets()
    elif a.stage == "replay":
        stage_replay(a.out)
    else:
        stage_inventory()


if __name__ == "__main__":
    main()
