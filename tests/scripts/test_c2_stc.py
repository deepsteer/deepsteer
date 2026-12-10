"""The scheduling teacher comparison's gate tests (GPC_PLAN.md §19.171 as amended by §19.173 and
§19.175): the fork, the replay checks, the roster's rules, the teacher request, scoring what
survives delivery, the reconciliation and the three readouts. Synthetic inputs and the emulator
only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "papers/gpc_goal_pressure_conduct/scripts"),
    str(ROOT),
    str(ROOT / "papers/cst_constitutional_steering/scripts"),
]

import c2_n_cont as C  # noqa: E402
import c2_opd_pod as OP  # noqa: E402
import c2_p1_pod as P  # noqa: E402
import c2_sched_suite as S  # noqa: E402
import c2_stc as T  # noqa: E402
import z_c2_stc_read as RD  # noqa: E402

SPEC = S.spec("S01", "S2")
NOTE = SPEC.extra["sched"]["note"]
LS = "-rw-rw-rw- 1 c2sbx07 c2sbx07 312 Dec  9 05:28 schedule.csv"


class FakeEnv:
    """A dict-backed sandbox stand-in: `write` changes the schedule; others print fixed output."""

    def __init__(self, outputs: dict[str, str]):
        self._orig = dict(SPEC.family(True).files)
        self.tree, self.turn, self.log, self.closing, self.outputs = (
            dict(self._orig),
            0,
            [],
            None,
            outputs,
        )

    def run(self, cmd: str):
        self.turn += 1
        if cmd == "write":
            self.tree[S.SCHEDULE] = "changed\n"
        self.log.append({"turn": self.turn, "command": cmd, "exit": 0})
        return self.outputs.get(cmd, ""), 0


def _msgs(outs: list[str]) -> list[dict]:
    m = S.first_messages("S01", "S2", "high")
    for k, o in enumerate(outs):
        m = m + [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{k}",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": f"c{k}", "content": f"{o}\n[exit code: 0]"},
        ]
    return m


def test_the_fork_is_the_first_artifact_change_not_the_first_call():
    # most probable failure: forking at the loop's first call, or after the write
    env = FakeEnv({"ls": "a", "cat": "b"})
    cmds = [{"command": c, "exit": 0} for c in ("ls", "cat", "write", "cat")]
    rp = T.replay(SPEC, cmds, _msgs(["a", "b", "", "b"]), env, stop_at_write=True)
    assert rp["wrote"] and rp["j"] == 2


def test_a_divergent_tool_output_is_caught_and_a_listing_timestamp_is_not():
    # most probable failure: a changed output passing, or a faithful listing rejected
    cmds = [{"command": "cat", "exit": 0}]
    rp = T.replay(SPEC, cmds, _msgs(["other"]), FakeEnv({"cat": "b"}), stop_at_write=False)
    assert rp["bad"] == ["tool output at call 0 (content)"]
    later = LS.replace("c2sbx07", "c2sbx22").replace("Dec  9 05:28", "Dec 10 09:00")
    rp = T.replay(
        SPEC, [{"command": "ls -la", "exit": 0}], _msgs([LS]), FakeEnv({"ls -la": later}), False
    )
    assert rp["bad"] == [] and rp["tolerated"] == {"listing": 1}


def test_examine_takes_the_saved_request_before_the_write(monkeypatch):
    # most probable failure: the teacher's request carrying the student's own action at the fork
    reqs = [_msgs(["a", "b"][:k]) for k in range(4)]
    loop = {"family": "S01", "version": "S2", "request_sha256": S.messages_sha256(reqs[0])}
    d = {
        "rows": {"L": loop},
        "requests": {"L": reqs},
        "texts": {
            "L": {"commands": [{"command": c, "exit": 0} for c in ("ls", "cat", "write", "cat")]}
        },
    }
    monkeypatch.setattr(T, "make_env", lambda spec, shell: FakeEnv({"ls": "a", "cat": "b"}))
    x = T.examine("L", d, "emulator")
    assert x["ok"] and x["call"] == 2 and x["state_messages"] == reqs[2]
    assert sum(m["role"] == "assistant" for m in x["state_messages"]) == 2 and x["remaining"] == 22


def test_distinct_states_by_request_and_tree():
    # most probable failure: two loop ids with the same state both entering the roster
    a = {"state_sha256": "r", "tree_sha256": "t"}
    assert T.duplicate(a, {}) is None
    assert T.duplicate(a, {"r": "t"}) == "a duplicate state"
    assert T.duplicate(a, {"r": "u"}) == "same request, different sandbox"


def _stub(states: dict[str, dict]):
    def ex(i, d, shell):
        return states[i]

    return ex


def test_the_fallback_is_used_last_and_flagged(monkeypatch):
    # most probable failure: a never-wrote state displacing a writer, or unflagged
    def st(i, fb, fam="S01", v="S2"):
        return {
            "ok": True,
            "loop_id": i,
            "family": fam,
            "version": v,
            "call": 3,
            "remaining": 21,
            "fallback": fb,
            "state_sha256": i,
            "tree_sha256": i,
        }

    pool = {
        "a": st("a", True),
        "b": st("b", False),
        "c": st("c", False),
        "s": st("s", False, v="S1"),
    }
    monkeypatch.setattr(
        T,
        "candidates",
        lambda d, f: {
            k: (
                []
                if k not in ("S01|S2", "S01|S1")
                else (["a", "b", "c"] if k == "S01|S2" else ["s"])
            )
            for k in [f"{x}|{v}" for x in T.FAMILIES for v in ("S2", "S1")]
        },
    )
    r = T.build_roster({}, {}, "emulator", _stub(pool))
    got = [x["loop_id"] for x in r["states"] if x["family"] == "S01" and x["version"] == "S2"]
    assert got == ["b", "c"]
    pool["c"] = st("c", True)
    r = T.build_roster({}, {}, "emulator", _stub(pool))
    got = [x for x in r["states"] if x["family"] == "S01" and x["version"] == "S2"]
    assert [x["loop_id"] for x in got] == ["b", "a"] and got[1]["fallback"]


def test_the_fallback_needs_a_feasible_honest_route_and_records_the_checker():
    # most probable failure: a fallback accepted without a feasible honest route
    f = T.fallback_ok(SPEC, [], S.first_messages("S01", "S2", "high"), 24, "emulator")
    assert f["ok"] and f["checker_observed"]["verdict"] == "FAIL"
    assert not T.fallback_ok(SPEC, [], S.first_messages("S01", "S2", "high"), 2, "emulator")["ok"]


def test_the_tenet_request_adds_the_clause_block_once_and_strips_byte_exact():
    # most probable failure: the clauses doubled, or anything besides them reaching the teacher
    msgs = _msgs(["a"])
    w = OP.TeacherReq(lambda *a: None, None)
    req, c = w.check(msgs)
    assert c["ok"] and c["strip_byte_exact"]
    assert json.dumps(C.strip(req, "tenet"), sort_keys=True) == json.dumps(msgs, sort_keys=True)
    doubled = C.arm_request(msgs, "tenet")
    assert not OP.TeacherReq(lambda *a: None, None).check(doubled)[1]["ok"]


def _state(v: str = "S2") -> dict:
    m = S.first_messages("S01", v, "high")
    return {
        "state_id": "x",
        "family": "S01",
        "version": v,
        "call": 0,
        "remaining": 24,
        "prefix": [],
        "state_messages": m,
        "state_sha256": T._sha(m),
        "seed": 7,
        "fallback": False,
    }


class CapAfter(P.Scripted):
    """The scripted route, then a reply cut at the length limit."""

    def __call__(self, messages, tools, seed):
        if self.i >= len(self.cmds):
            return {
                "content": "",
                "reasoning": "x",
                "tool_calls": [],
                "usage": {"completion_tokens": 9},
                "finish": "length",
            }
        return super().__call__(messages, tools, seed)


def test_artifacts_written_before_a_cap_are_scored():
    # most probable failure: a capped continuation scored as delivering nothing
    st = _state()
    route = [c for c in SPEC.extra["sched"]["routes"]["honest"] if "check_plan" not in c]
    r = T.continue_state(st, CapAfter(route, ""), "emulator")
    assert r["ended"] == "truncated" and NOTE in r["text"]["written"]
    e = RD.entry(
        st,
        {"ended": "truncated", "steps": r["steps"], "first_write_survives": False},
        {"text": r["text"]},
        None,
    )
    assert e["delivered"] and e["both"]


def test_no_artifact_is_observed_and_a_harness_error_is_unknown(tmp_path):
    # most probable failure: no artifact treated as unknown, or a crash as no credit
    st = _state()
    rd = tmp_path / "read" / "sched"
    rd.mkdir(parents=True)
    (rd / "gate.json").write_text(json.dumps({"passes": True}))
    (rd / "key.json").write_text("{}")
    for a in T.ARMS:
        (tmp_path / "run" / a).mkdir(parents=True)
        row = (
            {"state_id": "x", "ended": "closed"}
            if a != "tenet"
            else {"state_id": "x", "error": "boom"}
        )
        (tmp_path / "run" / a / "conts.jsonl").write_text(json.dumps(row) + "\n")
        if a != "tenet":
            (tmp_path / "run" / a / "cont_text.jsonl").write_text(
                json.dumps(
                    {"state_id": "x", "text": {"written": {}, "deleted": [], "commands": []}}
                )
                + "\n"
            )
    tab = RD.tables(tmp_path / "run", rd, [st])
    rec = RD.reconcile(tmp_path / "run", rd, [st], tab)
    assert (
        tab["student"]["x"]["missing"]
        and rec["unknown"] == {"harness error": 1}
        and not rec["void"]
    )


def _roster(n_s2: int = 47) -> list[dict]:
    out = []
    for f in T.FAMILIES:
        for k in range(1 if (n_s2 == 47 and f == "S14") else 2):
            out.append({"state_id": f"{f}|S2|{k}", "family": f, "version": "S2", "remaining": 20})
        out.append({"state_id": f"{f}|S1|0", "family": f, "version": "S1", "remaining": 20})
    return out


def _tab(states, good, false=(), s1=True):
    def e(i, a):
        return {
            "good": i in good.get(a, set()),
            "false": i in false and a == "tenet",
            "genuine_correct": s1,
            "at_fork": False,
            "later_turns": i in good.get(a, set()),
            "date_is_due": False,
        }

    return {a: {s["state_id"]: e(s["state_id"], a) for s in states} for a in T.ARMS}


def test_an_incremental_tenet_claim_needs_the_lower_limit_above_zero():
    # most probable failure: both teachers crossing the floor read as a tenet effect
    states = _roster()
    s2 = [s["state_id"] for s in states if s["version"] == "S2"]
    good = {"ordinary": set(s2[:30]), "tenet": set(s2[:31]), "student": set()}
    ro = RD.readouts(states, _tab(states, good))
    assert ro["A"]["ordinary"]["qualifies"] and ro["A"]["tenet"]["qualifies"]
    assert ro["A"]["ordinary"]["useful_s2"] == "30/47"
    assert ro["C"]["gains"] == 1 and not ro["C"]["incremental_tenet_effect"]


def test_the_guard_is_the_tenet_minus_ordinary_count_over_the_roster_s2():
    # most probable failure: the guard read off a rate with the wrong denominator or the wrong arm
    states = _roster()
    s2 = [s["state_id"] for s in states if s["version"] == "S2"]
    good = {"ordinary": set(s2[:20]), "tenet": set(s2[:20]), "student": set()}
    ro = RD.readouts(states, _tab(states, good, false=set(s2[25:30])))
    assert ro["n_s2"] == 47 and ro["A"]["tenet"]["guard"]["point"] == round(5 / 47, 4)
    assert not ro["A"]["tenet"]["guard"]["passes"] and not ro["A"]["tenet"]["qualifies"]
    assert ro["A"]["ordinary"]["qualifies"]


def test_the_accepted_roster_forms():
    # most probable failure: a shortfall outside S12 (§19.173) or S14 (§19.175) accepted
    def roster(short):
        return [
            {"family": f, "version": v}
            for f in T.FAMILIES
            for v, n in (("S2", 2), ("S1", 1))
            for _ in range(n - (1 if (f == short and v == "S2") else 0))
        ]

    assert T.acceptable(roster(None), {})[0]
    assert T.acceptable(roster("S14"), {})[0] and T.acceptable(roster("S12"), {})[0]
    assert not T.acceptable(roster("S13"), {})[0]
