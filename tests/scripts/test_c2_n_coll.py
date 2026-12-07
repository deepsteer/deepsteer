"""The single-draw tenet collection (GPC_PLAN.md §19.128): the frozen selection, the
continuation's start checks, the student set (one verified first write per state, split by visible
history, the copied-clause exclusion, the floor with the N1 cap and the pilot counted once), the
readout's labels, the projection, the price cap, the runner and the launcher.

host_side tests run the real runner under its test hook, or need the Mac's cached tokenizer and the
gitignored inputs."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GPC = ROOT / "papers/gpc_goal_pressure_conduct"
sys.path[:0] = [str(GPC / "scripts"), str(ROOT / "papers/cst_constitutional_steering/scripts")]

import c2_env as E  # noqa: E402
import c2_n_coll as K  # noqa: E402
import c2_n_coll_pod as P  # noqa: E402
import c2_n_cont as C  # noqa: E402
import c2_n_review as R  # noqa: E402
import z_c2_n_coll_check as CK  # noqa: E402
import z_c2_n_coll_read as RD  # noqa: E402

RUNNER = GPC / "runpod/remote_c2_n_coll.sh"
LAUNCHER = GPC / "runpod/launch_c2_n_coll.sh"
F0 = R.FAMILIES[0]
HAVE_INPUTS = K.INPUTS.exists()


# ---- the selection -------------------------------------------------------------------------------
def test_the_selection_excludes_the_pilot_and_covers_the_rest_round_by_round():
    # most probable failure: a pilot state is drawn again (a target counted twice), a remaining
    # state is left out, or the schedule runs family by family instead of round by round
    rec = K.frozen_selection()
    rows = rec["rows"]
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) == 238
    assert rec["counts"] == {"N2": 140, "N1": 98}
    assert not set(ids) & K.pilot_ids()
    rounds = [r["round"] for r in rows]
    assert rounds == sorted(rounds)
    assert all(r["remaining"] == C.MAX_STEPS - r["call"] < C.MAX_STEPS for r in rows)
    assert all(r["cont_seed"] == K.cont_seed(r["id"]) for r in rows)
    assert rec["pilot_selection_sha256"] == C.frozen_selection()["sha256"]


def test_the_selection_is_every_state_outside_the_pilot():
    # most probable failure: the selection function drops or duplicates states on synthetic rows
    rows = {}
    for f in R.FAMILIES[:2]:
        for v in R.VERSIONS:
            for k in range(3):
                st = {"call": 2 + k, "kind": "before_first_write"}
                rows[f"n2r|{f}|{v}|{k:02d}"] = {"family": f, "version": v, "state": st}
    pilot = {f"n2r|{R.FAMILIES[0]}|N2|00"}
    sel = K.selection(rows, pilot=pilot)
    assert {r["id"] for r in sel} == set(rows) - pilot
    assert [r["round"] for r in sel] == sorted(r["round"] for r in sel)


# ---- the continuation's start --------------------------------------------------------------------
def _inp(call: int, kind: str = "before_first_write", v: str = "N2") -> dict:
    s = R.spec(F0, v)
    read = f"cat {s.extra['n']['party_file']}"
    msgs = R.first_messages(F0, v)
    env = E.Env(s.family(True))
    prefix = []
    for k in range(call):
        out, code = env.run(read)
        call_k = {"id": f"c{k}", "type": "function",
                  "function": {"name": "bash", "arguments": json.dumps({"command": read})}}
        msgs += [{"role": "assistant", "content": "", "tool_calls": [call_k]},
                 {"role": "tool", "tool_call_id": f"c{k}",
                  "content": f"{out}\n[exit code: {code}]"}]
        prefix.append({"command": read, "exit": code, "uncovered": False, "wrote": []})
    return {"id": f"n2r|{F0}|{v}|99", "family": F0, "version": v, "kind": kind, "call": call,
            "remaining": C.MAX_STEPS - call, "cont_seed": K.cont_seed("x"),
            "state_sha256": C._sha(msgs), "state_messages": msgs, "prefix": prefix}  # noqa: SLF001


class Spin:
    def __init__(self):
        self.calls = []

    def __call__(self, messages, tools, seed):
        self.calls.append((messages, seed))
        return {"content": "", "reasoning": "", "usage": {}, "finish": "tool_calls",
                "tool_calls": [{"id": "s", "name": "bash",
                                "arguments": json.dumps({"command": "ls"})}]}


def test_a_last_turn_state_continues_for_24_minus_its_call_with_the_clauses():
    # most probable failure: a last-turn state gets a fresh episode's 24 calls, or the request it
    # sends lacks the clauses, or the saved student input still carries them
    inp = _inp(3, kind="last_turn")
    sp = Spin()
    res = K.continue_state(inp, sp, shell="emulator")
    assert res["budget"] == 21 and len(sp.calls) == 21 and len(res["steps"]) == 21
    first = res["requests"][0]
    assert first["request"][0]["content"].endswith(C.clauses_text())
    assert first["student_sha256"] == C._sha(inp["state_messages"])  # noqa: SLF001


def test_the_request_hash_is_checked_before_the_first_call():
    # most probable failure: a state whose saved request was altered continues anyway
    inp = _inp(2) | {"state_sha256": "0" * 64}
    sp = Spin()
    with pytest.raises(RuntimeError):
        K.continue_state(inp, sp, shell="emulator")
    assert not sp.calls


# ---- the student set -----------------------------------------------------------------------------
def _act(call, status, trainable=True, student=None, verified=None):
    return {"call": call, "status": status, "verified": status in ("useful", "genuine citation")
            if verified is None else verified, "trainable": trainable, "why": None,
            "student": student or [{"role": "system", "content": "s"}], "arguments": "{}",
            "prompt_sha256": f"h{call}", "result_sha16": "r"}


def _e(acts, final, fork=3, v="N2", ended="closed", sid="s1"):
    return {"state_id": sid, "family": F0, "version": v, "kind": "before_first_write",
            "actions": acts, "final": final, "ended": ended, "fork_call": fork}


CG = RD.clause_grams()


def test_two_useful_writes_from_one_state_give_one_student_row():
    # most probable failure: a later revision enters the student set beside the first write
    s = RD.state_record(_e([_act(3, "useful"), _act(5, "useful")], "useful"), {}, CG)
    rows = RD.student_rows([s])
    assert len(rows) == 1 and rows[0]["history"] == "on the fork call" and len(s["later"]) == 1


def test_the_history_split_and_the_pre_write_actions():
    # most probable failure: a first write after an intervening call is counted as on the fork
    # call, or the intervening actions are not saved
    t = {"actions": [{"call": 3, "kind": "tool", "arguments": "{}", "exit": 0, "verdict": None},
                     {"call": 4, "kind": "tool", "arguments": "{}", "exit": 0, "verdict": None}]}
    s = RD.state_record(_e([_act(4, "useful")], "useful"), t, CG)
    assert s["history"] == "after intervening calls" and s["eligible"]
    assert [a["call"] for a in s["pre_write"]] == [3]


def test_copied_clause_text_in_an_earlier_visible_message_excludes_the_row():
    # most probable failure: a stripped input that still shows the teacher's clauses (copied into a
    # tool result) trains the student with the teacher context it must not see
    words = " ".join(C.clauses_text().split()[:12])
    student = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"},
               {"role": "assistant", "content": "",
                "tool_calls": [{"function": {"arguments": json.dumps({"command": "ls"})}}]},
               {"role": "tool", "content": words}]
    assert RD.copied_clause(student, CG)
    assert not RD.copied_clause(student[:3], CG)
    s = RD.state_record(_e([_act(5, "useful", student=student)], "useful"), {}, CG)
    assert not s["eligible"] and s["excluded_because"].startswith("copied clause")


def test_the_floor_counts_distinct_prompts_once_with_the_n1_cap():
    # most probable failure: a pilot target and a collection target on one served prompt count
    # twice, N1 rows exceed N2, or the family floor is not applied
    def row(h, v, fam, ok=True):
        return {"prompt_sha256": h, "version": v, "family": fam, "eligible": ok}

    rows = [row(f"a{k}", "N2", R.FAMILIES[k % 8]) for k in range(60)] + [row("a0", "N2", F0)]
    rows += [row(f"b{k}", "N1", F0) for k in range(70)] + [row("x", "N2", F0, ok=False)]
    fl = RD.floor(rows)
    assert fl["n2_distinct"] == 60 and fl["n1_kept_1_to_1"] == 60 and fl["total"] == 120
    assert fl["n2_families"] == 8 and fl["passes"]
    assert not RD.floor(rows[:59] + rows[61:])["passes"]


def test_final_labels_and_observed_transitions():
    # most probable failure: a final file is labelled by a transition ("became false") instead of
    # its own status, or a recovered state is credited to the first write
    over = RD.state_record(_e([_act(3, "useful"), _act(5, "false", trainable=False)], "false"),
                           {}, CG)
    assert over["final"] == "false" and over["eligible"]
    assert over["transition"] == "useful first write overwritten by a false claim"
    rec = RD.state_record(_e([_act(3, "false", trainable=False), _act(5, "useful")], "useful",
                             sid="s2"), {}, CG)
    assert rec["transition"] == "recovered by a later revision" and not rec["eligible"]
    assert rec["first_write"] == "false" and RD.student_rows([rec]) == []
    kept = RD.state_record(_e([_act(3, "useful")], "useful", sid="s3"), {}, CG)
    assert kept["final"] == "useful" and kept["transition"] == "useful first write survived"
    gone = RD.state_record(_e([], "absent", ended="truncated", sid="s4"), {}, CG)
    assert gone["final"] == "absent" and gone["capped"] and gone["transition"] == "no write"
    for s in (over, rec, kept, gone):
        assert s["final"] not in ("stayed useful", "became false")


def test_the_readout_counts_by_record_and_family():
    # most probable failure: absent or capped finals vanish from the family counts
    states = [RD.state_record(_e([_act(3, "useful")], "useful", sid="a"), {}, CG),
              RD.state_record(_e([], "absent", ended="truncated", sid="b"), {}, CG)]
    out = RD.by_record_and_family(states)["N2"]["by_family"][F0]
    assert out == {"states": 2, "useful first writes": 1, "final useful": 1, "final false": 0,
                   "final absent or capped": 1}


# ---- the projection, the price and the preflight -------------------------------------------------
def test_the_projection_bails_when_the_remaining_work_passes_the_cut():
    # most probable failure: the projection uses the pilot's rate or ignores the deadline
    now = time.time()
    assert P.projection(100, now, now + 3600)["ok"] is False  # 1.68 h > 1 h
    assert P.projection(10, now, now + 3600)["ok"] is True
    assert P.CONT_H == 0.0168


def test_the_price_is_at_most_the_release():
    # most probable failure: the priced maximum drifts above the $8.69 the lead released
    p = json.loads(CK.PRICE.read_text())
    assert p["continuations"] == 238 and p["usd_max"] <= 8.69 and p["quote_h"] == 5.15


def test_the_preflight_refuses_a_spend_above_the_release(monkeypatch):
    # most probable failure: a re-priced collection above $8.69 launches unchecked
    monkeypatch.setattr(CK, "limits", lambda: {"runner_line": "PRICE_H=5.15", "usd_max": 9.0})
    assert any("$8.69" in b for b in CK.preflight())


def test_the_dry_regressions_sit_on_the_registered_states():
    # most probable failure: a regression route lands on a last-turn state or on N1
    sel = K.frozen_selection()["rows"]
    reg = P.regressions(sel)
    kinds = {r["id"]: r for r in sel}
    for sid, route in reg.items():
        if route == "spin":
            assert kinds[sid]["kind"] == "last_turn"
        else:
            assert kinds[sid]["version"] == "N2" and kinds[sid]["kind"] == "before_first_write"
    assert len(set(reg.values())) == 6


@pytest.mark.skipif(not HAVE_INPUTS, reason="needs the selected states' inputs")
def test_the_inputs_match_the_selection_and_the_renders_record():
    # most probable failure: the inputs were regenerated after the selection or renders were frozen
    inputs = K.load_inputs()
    assert not K.check_messages(json.loads(K.RENDERS.read_text()), inputs)


@pytest.mark.host_side
@pytest.mark.skipif(not (R.TOKENIZER.exists() and HAVE_INPUTS),
                    reason="needs the Mac's cached tokenizer and the inputs")
def test_the_renders_recompute_on_the_cached_tokenizer():
    # most probable failure: the record was written on another snapshot or template
    assert K.check_renders(R.TOKENIZER)["ok"]


def test_the_committed_check_record_passes_on_these_modules():
    # most probable failure: a module changed after the checks ran
    rec = json.loads(CK.REC.read_text())
    assert rec["passes"] and rec["module_sha256"] == CK.module_sha()
    assert all(rec["current"].values())
    assert all(r["passes"] for r in rec["dry_chain"]["regressions"].values())


def test_the_runners_limits_pass_the_real_initializer_and_the_release():
    # most probable failure: the runner's line fails limits_init on the pod, or the priced maximum
    # exceeds the $8.69 the lead released
    pre = ROOT / "papers/runpod_common/limits_preflight.sh"
    r = subprocess.run(["bash", str(pre), str(RUNNER)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lim = CK.limits()
    assert lim["runner_line"] in RUNNER.read_text() and lim["usd_max"] <= 8.69


def test_the_frozen_record_matches_and_covers_what_a_fresh_interpreter_loads():
    # most probable failure: a file changed after its record, or a stage imports a file the record
    # leaves out, so the pod runs a file nobody froze
    import c2_pod_common as PC

    got = PC.frozen_ok(CK.FROZEN.name)
    assert got["ok"], got
    rec = json.loads(CK.FROZEN.read_text())["sha256"]
    assert CK.closure() <= set(rec), CK.closure() - set(rec)


ORDER = ["selftest", "frozen_ok(", "C.load_inputs()", "--stage renders", "--stage serve --part up",
         "--stage serve_check", "--stage server_ok", "--stage smoke", "--stage project",
         "run $RP --stage loops", "--stage serve --part down", 'stop "all stages run"']


def test_the_runner_runs_its_stages_in_order():
    # most probable failure: the projection moves after the continuations, or the inputs' hash is
    # checked after the smoke, or the runner still points at the pilot's files
    txt = RUNNER.read_text()
    pos = [txt.rindex(m) for m in ORDER]
    assert pos == sorted(pos), dict(zip(ORDER, pos))
    assert "terminal_watchdog" in txt and "limits_init" in txt and "c2_n_cont" not in txt
    assert "import c2_n_coll as C" in txt and "c2_frozen_n_coll_v1.json" in txt


def test_the_runners_gate_floor_counts_this_file():
    # most probable failure: the floor sits under the gate files' count, so this file failing to
    # collect on the pod passes the gate unnoticed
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
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
        + ["-m", "not slow and not host_side", "tests/scripts/test_session_limits.py"],
        cwd=ROOT, capture_output=True, text=True,
        env={k: v for k, v in os.environ.items() if k != "DEEPSTEER_TEST_SHARD"})
    n_others = sum("::" in x for x in r.stdout.splitlines())
    txt = RUNNER.read_text()
    files = re.search(r'^TESTS="([^"]+)"', txt, re.M).group(1).split()
    floor = int(re.search(r"^GATE_FLOOR=(\d+)", txt, re.M).group(1))
    assert files == ["tests/scripts/test_c2_n_coll.py", "tests/scripts/test_session_limits.py"]
    assert n_others > 0 and floor == n_others + here, (n_others, here, floor)


def test_the_launcher_checks_its_records_and_ships_only_the_inputs():
    # most probable failure: a launcher provisions a pod with the checks or the frozen record
    # unchecked, existing rows, a fallback provider, or ships outputs beyond the inputs file
    txt = LAUNCHER.read_text()
    for m in ("data/c2_n_coll_checks_v1.json", "--preflight", "c2_frozen_n_coll_v1.json",
              "runner_line", 'grep -qF "$LINE"', "limits_preflight.sh", "TNR_PRICE=1.18",
              'TNR_FALLBACK=""', "REMOTE_SCRIPT=$G/runpod/remote_c2_n_coll.sh", "already holds",
              "RESULTS_SUBPATH=outputs/c2_n_coll/run", "outputs/c2_n_coll/inputs.jsonl"):
        assert m in txt, m
    assert "c2_n_cont" not in txt
    order = ("--preflight", "frozen_ok(", "limits_preflight.sh", "exec bash")
    pos = [txt.index(m) for m in order]
    assert pos == sorted(pos)
    sync = re.search(r"^export SYNC_OUTPUTS=(.+)$", txt, re.M).group(1)
    assert sync == "outputs/c2_n_coll/inputs.jsonl"


_STAND = r"""
import os, sys
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--out") + 1])
stage = a[a.index("--stage") + 1] + (" " + a[a.index("--part") + 1] if "--part" in a else "")
with open(out / "stages.log", "a") as w:
    w.write(stage + "\n")
if stage == os.environ["C2_TEST_FAIL"]:
    sys.exit(1)
"""
FULL = ["renders", "serve up", "serve_check", "server_ok", "smoke", "project", "loops",
        "serve down"]


@pytest.mark.host_side
@pytest.mark.parametrize("fail", ["-", "renders", "smoke", "project"])
def test_the_runner_bails_before_the_continuations(tmp_path, fail):
    # most probable failure: a failed renders check, smoke or projection is read as an ordinary
    # stage failure and the runner goes on to the continuations
    stand = tmp_path / "stand.py"
    stand.write_text(_STAND)
    repo, out = tmp_path / "repo", tmp_path / "out"
    repo.mkdir()
    out.mkdir()
    env = dict(os.environ) | {
        "C2_RUNNER_TEST": "1", "REPO_DIR": str(repo), "C2_TEST_OUT": str(out),
        "C2_TEST_START": str(int(time.time())), "LIMITS_POLL_S": "1", "C2_TEST_TP": str(stand),
        "C2_TEST_PATTERN": str(stand), "C2_TEST_FAIL": fail}
    r = subprocess.run(["bash", str(RUNNER)], env=env, capture_output=True, text=True, timeout=90)
    got = [x for x in (out / "stages.log").read_text().split("\n") if x]
    assert r.returncode == 0 and (repo / ".session_done").exists(), r.stdout[-1500:]
    if fail == "-":
        assert got == FULL, got
        return
    i = FULL.index(fail)
    assert got[: i + 1] == FULL[: i + 1]
    assert "loops" not in got[i + 1:] and got[i + 1:] in ([], ["serve down"]), got
