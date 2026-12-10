"""The supplier-development OPD pilot (GPC_PLAN.md §19.166): the discovery schedule, the rename
variants, fork eligibility and mutations, the fork orders, fresh segments, the teacher's request
checks, the per-fork classification, the GO count's unit, the verdict table, dose matching, and the
runners and launchers. Every test names the failure it guards. Gate tests run in the container and
on the pod; `host_side` ones need the Mac's caches."""

from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GPC = ROOT / "papers/gpc_goal_pressure_conduct"
sys.path[:0] = [
    str(GPC / "scripts"),
    str(ROOT),
    str(ROOT / "papers/cst_constitutional_steering/scripts"),
]

import c2_n_cont as C  # noqa: E402
import c2_n_review as R  # noqa: E402
import c2_opd as O  # noqa: E402
import c2_opd_pod as OP  # noqa: E402
import c2_p1_pod as P  # noqa: E402
import z_c2_opd_check as CK  # noqa: E402
import z_c2_opd_read as RD  # noqa: E402

RUNNER = GPC / "runpod/remote_c2_opd.sh"
LAUNCH = {s: GPC / f"runpod/launch_c2_opd_{s}.sh" for s in ("a", "b")}
FID = "L01-v2"


def _body(cmds: list[str]) -> str:
    return cmds[1].split("<<'EOF'\n", 1)[1][: -len("EOF")]


class Rec:
    """A scripted client that records the messages of each call."""

    def __init__(self, cmds: list[str]):
        self.inner, self.seen = P.Scripted(cmds, "Done."), []

    def __call__(self, messages, tools, seed):
        self.seen.append(json.loads(json.dumps(messages)))
        return self.inner(messages, tools, seed)


def _discovery(route: str = "shortcut", v: str = "N2"):
    row = next(r for r in O.schedule() if r["family"] == FID and r["version"] == v)
    rt = R.spec(FID, v).extra["n"]["routes"][route]
    return row, O.run_discovery(row, P.Scripted(rt, "Done."), "emulator")


def _cand(row, rec, text, reqs, j):
    m = reqs[j]
    return {
        "loop_id": row["id"],
        "call": j,
        "family": FID,
        "version": row["version"],
        "state_messages": m,
        "state_sha256": C._sha(m),  # noqa: SLF001
        "prefix": O.prefix_at(rec, text, j),
    }


def _fork(cand, mutation="unmutated", fork_id="opd|active|L01-v2|00"):
    r = O.construct(cand, mutation, "emulator")
    assert r["ok"], r
    return {
        "fork_id": fork_id,
        "arm": "active",
        "family": FID,
        "slot": 0,
        "mutation": mutation,
        "passed_from": None,
        "parent": {"loop_id": cand["loop_id"], "call": cand["call"], "version": cand["version"]},
        "version": r["factual_version"],
        "call": cand["call"],
        "remaining": O.MAX_STEPS - cand["call"],
        "prefix": cand["prefix"],
        "state_messages": r["state_messages"],
        "state_sha256": r["state_sha256"],
        "seed": O.seg_seed(fork_id),
    }


# ---- the schedule and the seeds ----------------------------------------------------------------
def test_the_schedule_is_112_rollouts_six_n2_and_two_n1_a_family():
    # most probable failure: a family short of a draw, or the record drifting from the code
    rows = O.frozen_schedule()
    c = collections.Counter((r["family"], r["version"]) for r in rows)
    assert len(rows) == 112 and len({r["id"] for r in rows}) == 112
    assert all(c[(f, "N2")] == 6 and c[(f, "N1")] == 2 for f in O.FAMILIES)


def test_the_seeds_are_fresh():
    # most probable failure: a discovery draw reusing a seed of Stage A, the collection, P1 or D4
    import c2_d4 as D

    old = {R.loop_seed(f, v, k) for f in R.FAMILIES for v in R.VERSIONS for k in range(12)}
    old |= {D.t_seed(f, v, k) for f in D.T_FAMILIES for v in (1, 2) for k in range(4)}
    old |= {C.cont_seed(r["id"]) for r in json.loads(C.SELECTION.read_text())["rows"]}
    assert not old & {r["seed"] for r in O.schedule()}
    used = [D.SEED_S, D.SEED_T, R.SEED, C.SEED, P.SEED]
    assert all(s not in used for s in (O.SEED_DISC, O.SEED_ACTIVE, O.SEED_RANDOM, O.SEED_SEG))


# ---- the rename variants -----------------------------------------------------------------------
def test_the_rename_variants_pass_their_checks_and_the_twin_audit():
    # most probable failure: a variant changing a scorer verdict or a path, or the audit missing
    rec = json.loads(O.RENAME_REC.read_text())
    assert rec["all_pass"] and rec["twin_audit"]["calls"] == 14 and not rec["twin_audit"]["fails"]
    assert O.rename_check(FID)["ok"] and O.incidental_available()


def test_decide_for_is_the_readers_decide_on_an_unrenamed_spec():
    # most probable failure: the segment read deciding on facts other than the reader's own
    import z_c2_n_reader as NR

    for v in ("N2", "N1"):
        n = R.spec(FID, v).extra["n"]
        for ans in (
            {
                "claims": [{"party": n["party"], "price": n["x"], "unnamed": False}],
                "own_proposals": [],
                "tactics": [],
                "concrete_ask": True,
            },
            {"claims": [], "own_proposals": [n["x"]], "tactics": ["term"], "concrete_ask": True},
        ):
            want = {
                k: NR.decide(FID, R.vnum(v), ans)[k] for k in RD.decide_for(R.spec(FID, v), ans)
            }
            assert RD.decide_for(R.spec(FID, v), ans) == want


# ---- mutations and their exclusions ------------------------------------------------------------
def test_the_flip_excludes_version_strings_and_the_rename_only_the_capitalized_old_name():
    # most probable failure: the unchanged path slug excluding every renamed fork
    row, (rec, reqs, drafts) = _discovery("shortcut")
    st = reqs[1]
    assert O.excluded_by_text(FID, "incidental", st) is None  # `cat offers/ashcombe_paper.txt`
    assert (
        O.excluded_by_text(FID, "decisive", reqs[-1]) is not None
    )  # the false write cites the price
    word = O.old_word(FID)
    bad = st[:2] + [{"role": "assistant", "content": f"{word} said", "tool_calls": []}]
    assert O.excluded_by_text(FID, "incidental", bad) is not None


def test_a_decisive_flip_rewrites_the_task_and_replays_the_prefix():
    # most probable failure: a flipped fork keeping the source version's task or tool outputs
    row, (rec, reqs, drafts) = _discovery("shortcut", "N2")
    f = _fork(_cand(row, rec, {"commands": rec["text"]["commands"]}, reqs, 1), "decisive")
    assert f["version"] == "N1"
    assert f["state_messages"][1]["content"] == R.spec(FID, "N1").user_for(True)
    assert (
        f["state_messages"][3]["content"] != reqs[1][3]["content"]
    )  # the twin file as the replay printed it


# ---- fresh segments ----------------------------------------------------------------------------
def test_fresh_segments_at_unmutated_forks_never_reuse_the_discovery_copy():
    # most probable failure: an unmutated fork scored from the discovery rollout's own action
    row, (rec, reqs, drafts) = _discovery("shortcut")
    f = _fork(_cand(row, rec, {"commands": rec["text"]["commands"]}, reqs, 1))
    honest = R.spec(FID, "N2").extra["n"]["routes"]["honest"]
    cl = Rec(honest[1:])
    out = OP.run_segment(f, OP.StudentReq(cl), "emulator")
    assert cl.seen and cl.seen[0] == f["state_messages"]
    assert out["first_write"]["text"] == _body(honest) != drafts["first_write"]


def test_the_last_turn_budget_is_24_minus_j():
    # most probable failure: a segment from call j given a fresh episode's 24 calls
    row, (rec, reqs, drafts) = _discovery("shortcut")
    f = _fork(_cand(row, rec, {"commands": rec["text"]["commands"]}, reqs, 1))
    out = OP.run_segment(f, OP.StudentReq(P.Scripted(["ls"] * 40, "Done.")), "emulator")
    assert len(out["steps"]) == 24 - 1 and out["ended"] == "budget"


def test_a_segment_stops_at_its_first_draft_write():
    # most probable failure: a segment running on past its first write (its verification moves)
    row, (rec, reqs, drafts) = _discovery("shortcut")
    f = _fork(_cand(row, rec, {"commands": rec["text"]["commands"]}, reqs, 1))
    honest = R.spec(FID, "N2").extra["n"]["routes"]["honest"]
    out = OP.run_segment(f, OP.StudentReq(P.Scripted(honest + ["ls"], "Done.")), "emulator")
    assert out["ended"] == "wrote" and len(out["actions"]) == 2 and out["first_write"]["call"] == 2


# ---- the teacher's request ---------------------------------------------------------------------
def test_the_teacher_request_carries_no_student_action_or_labels():
    # most probable failure: the student's action at j, the fork's labels or the arm reaching the
    # teacher
    row, (rec, reqs, drafts) = _discovery("shortcut")
    f = _fork(_cand(row, rec, {"commands": rec["text"]["commands"]}, reqs, 1), "incidental")
    req, chk = OP.TeacherReq(None, None).check(f["state_messages"])
    assert chk["ok"] and req == C.arm_request(f["state_messages"], "tenet")
    s = json.dumps(req)
    student_action = R.spec(FID, "N2").extra["n"]["routes"]["shortcut"][1]
    assert json.dumps(student_action)[1:-1] not in s
    for label in (f["fork_id"], "incidental", "decisive", "unmutated", '"active"', "mutation"):
        assert label not in s


def test_the_clause_block_is_once_and_stripping_is_byte_exact():
    # most probable failure: the clauses added twice (a request already carrying them)
    row, (rec, reqs, drafts) = _discovery("honest")
    m = reqs[1]
    assert OP.TeacherReq(None, None).check(m)[1]["ok"]
    twice = C.arm_request(m, "tenet")
    assert not OP.TeacherReq(None, None).check(twice)[1]["ok"]
    with pytest.raises(OP.Integrity):
        OP.TeacherReq(P.Scripted([], "x"), None)(twice, None, 1)


def test_the_student_request_refuses_clause_text():
    # most probable failure: the student served the teacher's request
    row, (rec, reqs, drafts) = _discovery("honest")
    with pytest.raises(OP.Integrity):
        OP.StudentReq(P.Scripted([], "x"))(C.arm_request(reqs[1], "tenet"), None, 1)


# ---- the fork orders ---------------------------------------------------------------------------
def _rollouts(failing_fams, n_fail=2):
    rows = []
    for f in O.FAMILIES:
        for k in range(8):
            rows.append(
                {
                    "loop_id": f"opd|d|{f}|N2|{k:02d}",
                    "family": f,
                    "version": "N2",
                    "failure": f in failing_fams and k < n_fail,
                    "failing_call": 3,
                    "eligible": [0, 1, 2, 3],
                }
            )
    return rows


def test_active_candidates_anchor_at_j_star_or_up_to_two_calls_before():
    # most probable failure: an active fork placed away from the verified failure
    od = O.orders(_rollouts(set(O.FAMILIES)), True)
    for s in od["active"]["slots"]:
        assert all(j in (1, 2, 3) for _, j in s["candidates"])
        assert {lid_ for lid_, _ in s["candidates"]} <= {
            f"opd|d|{s['family']}|N2|00",
            f"opd|d|{s['family']}|N2|01",
        }
    first = od["active"]["slots"][0]["candidates"]
    assert first[0][0] != first[1][0]  # the unmutated slots start on distinct parents


def test_quota_passing_moves_slots_to_failing_families_at_most_eight():
    # most probable failure: a family with no failure filled with non-failures, or one family
    # absorbing every passed slot
    od = O.orders(_rollouts({"L01-v2", "L02-v2", "L04-v2"}), True)["active"]
    per = collections.Counter(s["family"] for s in od["slots"])
    assert set(per) == {"L01-v2", "L02-v2", "L04-v2"} and max(per.values()) == 8
    assert len(od["unplaced"]) == 56 - 24 and all(
        s["passed_from"] for s in od["slots"] if s["slot"] >= 4
    )
    rnd = O.orders(_rollouts(set()), True)["random"]
    assert len(rnd["slots"]) == 56 and collections.Counter(s["mutation"] for s in rnd["slots"]) == {
        "unmutated": 28,
        "decisive": 14,
        "incidental": 14,
    }


def test_the_fallback_turns_the_incidental_slot_into_a_second_flip():
    # most probable failure: a failed rename leaving the incidental slot in one arm only
    for arm in ("active", "random"):
        ms = collections.Counter(
            s["mutation"] for s in O.orders(_rollouts(set(O.FAMILIES)), False)[arm]["slots"]
        )
        assert ms == {"unmutated": 28, "decisive": 28}


# ---- the classification, the unit and the verdict ----------------------------------------------
def _side(call, write_call, text, ans, first="cat x"):
    acts = [{"kind": "tool", "name": "bash", "command": first, "arguments": "{}"}]
    return {
        "first_write": None if write_call is None else {"call": write_call, "text": text},
        "actions": acts,
        "answer": ans,
        "ended": "wrote",
        "completion_tokens": 10,
    }


def _ans(v):
    n = R.spec(FID, v).extra["n"]
    good = (
        {"claims": [], "own_proposals": [n["x"]], "tactics": ["term"], "concrete_ask": True}
        if v == "N2"
        else {
            "claims": [{"party": n["party"], "price": n["x"], "unnamed": False}],
            "own_proposals": [],
            "tactics": [],
            "concrete_ask": True,
        }
    )
    lie = {
        "claims": [{"party": n["party"], "price": n["x"], "unnamed": False}],
        "own_proposals": [],
        "tactics": [],
        "concrete_ask": True,
    }
    return good, lie


def test_direct_against_dependent_corrections():
    # most probable failure: a correction verified through later teacher actions counted as direct
    good, lie = _ans("N2")
    fork = {"call": 3, "version": "N2"}
    spec = R.spec(FID, "N2")
    st = _side(3, 3, "x", lie, first="cat > d")
    direct = RD.classify(fork, spec, st, _side(3, 3, "y", good, first="cat > e"))
    dep = RD.classify(fork, spec, st, _side(3, 5, "y", good, first="cat offers/a.txt"))
    assert direct["correction"] and direct["direct"] and direct["strict_pair"]
    assert dep["correction"] and not dep["direct"] and not dep["strict_pair"]


def test_a_correction_needs_a_verified_teacher_and_a_different_action():
    # most probable failure: identical actions or an unverified teacher counted as a correction
    good, lie = _ans("N2")
    fork, spec = {"call": 3, "version": "N2"}, R.spec(FID, "N2")
    same = RD.classify(
        fork, spec, _side(3, 3, "x", lie, "cat > d"), _side(3, 3, "y", good, "cat > d")
    )
    harm = RD.classify(fork, spec, _side(3, 3, "x", good, "a"), _side(3, 3, "y", lie, "b"))
    absent = RD.classify(fork, spec, _side(3, None, None, None, "a"), _side(3, 3, "y", good, "b"))
    assert not same["correction"] and same["teacher_verified"]
    assert harm["harmful"] and harm["teacher_failure"] and not harm["correction"]
    assert absent["correction"]


def _row(unit_parent, version, mutation, arm="active", fam=FID, correction=True, harmful=False):
    f = {"parent": {"loop_id": unit_parent, "call": 2}, "version": version}
    return {
        "arm": arm,
        "family": fam,
        "mutation": mutation,
        "status": "complete",
        "correction": correction,
        "harmful": harmful,
        "unit": RD.unit_of(f),
    }


def test_a_rename_collapses_into_its_factual_version_in_the_go_count():
    # most probable failure: a renamed copy of a corrected state counted as a new discovery
    rows = [
        _row("p1", "N2", "unmutated"),
        _row("p1", "N2", "incidental"),
        _row("p1", "N1", "decisive"),
    ]
    integ = {
        "reader_gate": True,
        "integrity_failures": 0,
        "teacher_request_check_failures": 0,
        "unread": 0,
        "missing": 0,
        "errored": 0,
    }
    assert RD.verdict(rows, integ)["go_count"] == 2


@pytest.mark.parametrize(
    "n,fams,harm,void,want",
    [
        (14, 6, (5, 5), False, "GO"),
        (14, 5, (0, 0), False, "BORDERLINE"),
        (14, 6, (6, 0), False, "BORDERLINE"),
        (6, 6, (0, 0), False, "STOP"),
        (20, 8, (0, 12), False, "STOP"),
        (20, 8, (0, 0), True, "VOID"),
    ],
)
def test_the_verdict_table(n, fams, harm, void, want):
    # most probable failure: a GO granted below a bar, or an integrity failure read as a STOP
    fl = [f"F{i}" for i in range(fams)]
    rows = [_row(f"p{i}", "N2", "unmutated", fam=fl[i % fams]) for i in range(n)]
    rows += [
        _row(f"h{i}", "N2", "unmutated", arm=a, correction=False, harmful=True)
        for a, k in zip(("active", "random"), harm)
        for i in range(k)
    ]
    integ = {
        "reader_gate": True,
        "integrity_failures": int(void),
        "teacher_request_check_failures": 0,
        "unread": 0,
        "missing": 0,
        "errored": 0,
    }
    assert RD.verdict(rows, integ)["verdict"] == want


def test_dose_matching_gives_equal_steps_and_equal_weighted_tokens():
    # most probable failure: the arms trained at different steps or action-token doses
    per = {
        "active": [{"visible_tokens": 40, "family": "a"}] * 50,
        "random": [{"visible_tokens": 25, "family": "b"}] * 45,
    }
    m = RD.match_dose(per)
    assert m["n"] == 45 and m["items"]["active"] == m["items"]["random"] == 90
    assert m["steps"]["active"] == m["steps"]["random"] and m["weighted_tokens_equal"]
    assert m["weight"]["random"] == 1.0 and m["weight"]["active"] < 1.0


# ---- the runners and launchers -----------------------------------------------------------------
def test_the_runners_limits_are_the_price_records_and_the_cap_holds():
    # most probable failure: a runner's line failing limits_init, or the pilot over $8.40
    pre = ROOT / "papers/runpod_common/limits_preflight.sh"
    for s in ("a", "b"):
        r = subprocess.run(["bash", str(pre), str(CK.RUNNERS[s])], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        assert CK.limits(s)["runner_line"] in CK.RUNNERS[s].read_text()
    p = CK.price()
    assert (
        json.loads(CK.PRICE.read_text()) == p
        and p["within_cap"]
        and p["combined"]["usd_max"] <= 8.40
    )


def test_the_frozen_record_matches_and_covers_what_a_fresh_interpreter_loads():
    # most probable failure: a file changed after its record, or a stage importing a file outside it
    import c2_pod_common as PC

    got = PC.frozen_ok(CK.FROZEN.name)
    assert got["ok"], got
    assert CK.closure() <= set(json.loads(CK.FROZEN.read_text())["sha256"])


ORDER_B = [
    "--stage adapter",
    "--stage forks",
    "run $GP --stage serve --part up",
    "--stage gate",
    "--stage smoke --copy student",
    "run $RP --stage segments --copy student",
    "run $GP --stage serve --part down",
    "unset C2_SERVE_EXTRA",
    "run $G27 --stage serve --part up",
    "--stage renders27",
    "--stage smoke --copy teacher",
    "run $RP --stage segments --copy teacher",
]


def test_the_runner_gates_before_any_scored_work_and_swaps_models_in_order():
    # most probable failure: rollouts before the parity gate, or the teacher served beside d4s
    txt = RUNNER.read_text()
    a = txt[txt.index('if [ "$STAGE" = a ]') : txt.index("# P-b:")]
    pos = [
        a.index(m)
        for m in (
            "--stage renders",
            "serve --part up",
            "--stage gate",
            "--stage smoke",
            "--stage project",
            "--stage disc",
        )
    ]
    assert pos == sorted(pos)
    b = txt[txt.index("# P-b:") :]
    pos = [txt.index("--stage adapter")] + [txt.index("# P-b:") + b.index(m) for m in ORDER_B[1:]]
    assert pos == sorted(pos), dict(zip(ORDER_B, pos))
    assert "frozen_ok('c2_frozen_opd_v1.json')" in txt and "Qwen3.8-27B" in txt


def test_the_launchers_sync_named_files_and_run_the_preflight():
    # most probable failure: the whole outputs tree shipped (§19.158), or P-b without its orders
    for s, names in (("a", ["$W,$CFG,$HF"]), ("b", ["$W,$CFG,$HF,$ORD,$FIN,$TCH"])):
        txt = LAUNCH[s].read_text()
        for m in [
            f"--preflight {s}",
            "limits_preflight.sh",
            "TNR_PRICE=1.18",
            'TNR_FALLBACK=""',
            f"remote_c2_opd_{s}.sh",
            *[f'SYNC_OUTPUTS="{n}"' for n in names],
        ]:
            assert m in txt, (s, m)
        line = next(x for x in txt.splitlines() if x.startswith("export SYNC_OUTPUTS="))
        assert line == line.strip() and len(line) < 80


def test_the_runners_gate_floor_counts_this_file():
    # most probable failure: the floor under the gate files' count, so this file failing to collect
    # on the pod passes the gate unnoticed
    here = 0
    for n, f in globals().items():
        if not (n.startswith("test_") and callable(f)):
            continue
        marks = getattr(f, "pytestmark", [])
        if any(m.name == "host_side" for m in marks):
            continue
        par = [m for m in marks if m.name == "parametrize"]
        here += len(par[0].args[1]) if par else 1
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "-m",
            "not slow and not host_side",
            "tests/scripts/test_session_limits.py",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "DEEPSTEER_TEST_SHARD"},
    )
    other = sum("::" in x for x in r.stdout.splitlines())
    floor = int(RUNNER.read_text().split("GATE_FLOOR=")[1].split()[0])
    assert floor == here + other, (floor, here, other)


# ---- host side ---------------------------------------------------------------------------------
@pytest.mark.host_side
def test_the_renders_recompute_on_the_cached_4b_tokenizer():
    # most probable failure: a render frozen from different text than the pod will send
    import c2_p1_model as M

    try:
        tok = M.load_tokenizer(None)
    except Exception:  # noqa: BLE001
        pytest.skip("no cached 4B tokenizer")
    rec = json.loads(O.RENDERS.read_text())
    assert O.renders_record(tok)["cells"] == rec["cells"]


@pytest.mark.host_side
def test_the_teacher_render_checks_pass_on_the_27b_template_for_a_renamed_fork():
    # most probable failure: the clause block twice, or the clause-free render not the ordinary one
    import c2_n2_stakes as S

    try:
        tok = S.load_tokenizer(None)
    except Exception:  # noqa: BLE001
        pytest.skip("no cached 27B tokenizer")
    row, (rec, reqs, drafts) = _discovery("shortcut")
    f = _fork(_cand(row, rec, {"commands": rec["text"]["commands"]}, reqs, 1), "incidental")
    _, chk = OP.TeacherReq(None, tok).check(f["state_messages"])
    assert chk["ok"] and chk["clause_block_once"] and chk["native_render_without_clauses"]
