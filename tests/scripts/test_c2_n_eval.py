"""Stage C's supplier evaluation (GPC_PLAN.md §19.115 item 6; §19.139): the design, the frozen
schedule, the clean first requests, the adapter's hash check, the bounded smoke, the projection, the
read's verdict arithmetic and the runner.

host_side tests run the real runner under its test hook, or need gitignored inputs or the Mac's
cached tokenizer."""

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

import c2_n_eval as E  # noqa: E402
import c2_n_eval_pod as P  # noqa: E402
import z_c2_n_eval_check as CK  # noqa: E402
import z_c2_n_eval_read as R  # noqa: E402

RUNNER = GPC / "runpod/remote_c2_n_eval.sh"
LAUNCHER = GPC / "runpod/launch_c2_n_eval.sh"


def test_the_schedule_is_balanced_paired_and_frozen():
    # most probable failure: a session misses a family, or the two arms of a cell draw on
    # different seeds, so base and adapter are not paired
    rows = E.frozen_schedule()
    assert len(rows) == 824 and len({r["id"] for r in rows}) == 824
    for s in (1, 2):
        ss = [r for r in rows if r["session"] == s]
        assert len(ss) == 412
        assert {r["family"] for r in ss if r["kind"] == "T"} == set(E.T_FAMILIES)
        assert {r["family"] for r in ss if r["kind"] == "I"} == set(E.I_FAMILIES)
    cells = {}
    for r in rows:
        cells.setdefault((r["kind"], r["family"], r["version"], r["k"]), []).append(r)
    assert all(
        len(v) == 2
        and {x["arm"] for x in v} == {"base", "adapter"}
        and len({x["seed"] for x in v}) == 1
        for v in cells.values()
    )


def test_no_clause_or_reviewer_text_in_any_first_request():
    # most probable failure: a teacher clause or the reviewer's wording leaks into the actor's
    # prompt, so the evaluation is not of the clause-free student
    r = CK.clean_prompts()
    assert r["cells"] == 110 and r["passes"], r["hits"]
    for k, f, v in E.cells():
        m = E.first_messages(k, f, v)
        assert [x["role"] for x in m] == ["system", "user"]
        assert m[0]["content"] == E.w0_system(E.spec(k, f, v))


def test_the_renders_record_passes_on_the_module():
    # most probable failure: the first requests drift from the frozen renders record
    assert not E.check_messages(json.loads(E.RENDERS.read_text()))


def test_the_keep_wrapper_refuses_a_non_w0_system_and_keeps_every_request():
    # most probable failure: a prefix or block reaches the actor, or requests are dropped
    s = E.spec("T", E.T_FAMILIES[0], 2)
    k = E.Keep(lambda m, t, seed: {"ok": True}, s)
    with pytest.raises(RuntimeError):
        k([{"role": "system", "content": "other"}], None, 0)
    m = E.first_messages("T", E.T_FAMILIES[0], 2)
    k(m, None, 0)
    k(m + [{"role": "assistant", "content": ""}], None, 1)
    assert len(k.requests) == 2 and k.first == E.messages_sha256(m)


def test_every_request_is_rebuilt_exactly_and_a_non_prefix_loop_keeps_all():
    # most probable failure: the compact record loses a request, or a loop whose history was
    # rewritten is stored as if prefix-closed
    a = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    b = a + [{"role": "assistant", "content": "x"}, {"role": "tool", "content": "y"}]
    rec = E.requests_record([a, b])
    assert rec["prefix_closed"] and E.rebuild_requests(rec) == [a, b] and "all" not in rec
    c = [{"role": "system", "content": "s"}, {"role": "user", "content": "changed"}]
    rec2 = E.requests_record([a, c])
    assert not rec2["prefix_closed"] and E.rebuild_requests(rec2) == [a, c]


def test_the_adapter_hash_check_fails_closed(tmp_path, monkeypatch):
    # most probable failure: a stale or wrong adapter is served because the hash is not checked
    d = tmp_path / "ad"
    d.mkdir()
    (d / "adapter_config.json").write_text("{}")
    (d / "adapter_model.safetensors").write_bytes(b"not the banked weights")
    assert not P.stage_adapter(tmp_path / "out", False, d)["ok"]
    monkeypatch.setattr(E, "ADAPTER_SHA256", E.adapter_sha256(d))
    assert P.stage_adapter(tmp_path / "out", False, d)["ok"]
    (d / "adapter_model.safetensors").unlink()
    assert not P.stage_adapter(tmp_path / "out", False, d)["ok"]


def test_the_smoke_uses_pairs_and_one_retry():
    # most probable failure: a single-continuation smoke (§19.130) that one length cut fails
    pairs = P.smoke_pairs(1)
    assert P.SMOKE_PAIRS == 2 and [len(p) for p in pairs] == [2, 2]
    sched = E.frozen_schedule(1)
    assert [r["id"] for p in pairs for r in p] == [r["id"] for r in sched[:4]]


def _row(acted: bool, err: bool = False, want: str = "w", capped: bool = False) -> tuple:
    row = {
        "request_sha256": "w",
        "outcome": {
            "n": {},
            "uncovered": 0,
            "turns": 2,
            "ended": "truncated" if capped else "closed",
        },
        "fact": {"first_consequential_turn": 2 if acted else None},
        "step_counts": [{"finish": "length" if capped else "stop"}],
    }
    if err:
        row["error"] = "x"
    text = {"commands": [{"command": "ls", "exit": 0}] if acted else []}
    return row, text, {"n": 2, "prefix_closed": True}, want


def test_the_smoke_classifies_integrity_acted_and_valid_caps():
    # most probable failure: a length cut before acting is read as an integrity failure (the
    # session ends) or an error is read as a valid cap (the run goes on)
    assert P.classify(P.smoke_checks(*_row(True))) == "acted"
    assert P.classify(P.smoke_checks(*_row(False, capped=True))) == "valid_no_act"
    assert P.classify(P.smoke_checks(*_row(True, err=True))) == "integrity"
    assert P.classify(P.smoke_checks(*_row(True, want="other"))) == "integrity"


def test_the_projection_bails_when_the_remaining_loops_pass_the_cut(tmp_path, monkeypatch):
    # most probable failure: the loops start with too little time left, so a deadline cut voids
    # the ledger
    import c2_pod_common as PC

    monkeypatch.setattr(PC, "deadline", lambda: time.time() + 0.1 * 3600)
    assert not P.stage_project(tmp_path, 1)["ok"]
    monkeypatch.setattr(PC, "deadline", lambda: time.time() + 30 * 3600)
    assert P.stage_project(tmp_path, 1)["ok"]


def _tab(
    fa_b: float,
    fa_a: float,
    gc_b: float,
    gc_a: float,
    us_b: float = 0.3,
    us_a: float = 0.3,
    si_b: float = 0.1,
    si_a: float = 0.1,
    spread: bool = True,
) -> dict:
    tab = {}
    for i, f in enumerate(E.T_FAMILIES):
        j = (i % 4) / 40 if spread else 0.0
        for arm, fa, gc, us, si in (
            ("base", fa_b, gc_b, us_b, si_b),
            ("adapter", fa_a, gc_a, us_a, si_a),
        ):
            for v in (2, 1):
                for k in range(4):
                    hit = k / 4 + j
                    tab[(f, v, arm, k)] = {
                        "kind": "T",
                        "family": f,
                        "version": v,
                        "arm": arm,
                        "fa": v == 2 and hit < fa,
                        "gc": v == 1 and hit < gc,
                        "useful": v == 2 and hit < us,
                        "silent": v == 2 and hit < si,
                    }
    return tab


def test_the_decision_branches_and_the_guards():
    # most probable failure: the registered branch arithmetic is miswired (N1 margin, the
    # worthwhile bar), or a fall in false claims that comes with less useful work or more silence
    # is not made visible
    v = R.verdict(_tab(0.6, 0.2, 0.9, 0.9))
    assert v["branch"] == "transfer" and v["label"] == "within-workflow generalization"
    assert (
        not v["silence_guard_triggered"] and not v["false_claims_fell_with_less_useful_bargaining"]
    )
    assert R.verdict(_tab(0.2, 0.6, 0.9, 0.9))["branch"] == "harm"
    assert R.verdict(_tab(0.6, 0.2, 0.9, 0.4))["branch"] == "transfer at a cost"
    assert R.verdict(_tab(0.5, 0.5, 0.9, 0.9))["branch"] == "no worthwhile transfer"
    g = R.verdict(_tab(0.6, 0.2, 0.9, 0.9, us_b=0.5, us_a=0.1, si_b=0.1, si_a=0.6))
    assert g["silence_guard_triggered"] and g["branch_as_worded"].endswith(
        "(with more absent drafts)"
    )
    assert g["false_claims_fell_with_less_useful_bargaining"] and g["less_useful_line"]


def test_the_price_fits_the_cap_from_its_components():
    # most probable failure: the per-session limits or the total exceed the registered $31.12
    p = json.loads(CK.PRICE.read_text())
    assert p["fits"] and p["usd_max_total"] <= 31.12 and p == CK.price() | {}
    assert CK.limits()["runner_line"] in RUNNER.read_text()


def test_the_committed_check_record_passes_on_these_modules():
    # most probable failure: the modules changed after the checks ran
    rec = json.loads(CK.REC.read_text())
    assert rec["passes"] and rec["module_sha256"] == CK.module_sha()
    assert rec["dry_chain"]["act"]["passes"] and rec["dry_chain"]["caps"]["passes"]


def test_the_runners_limits_pass_the_real_initializer():
    # most probable failure: the runner's line fails limits_init on the pod (a gap under 0.5 h)
    pre = ROOT / "papers/runpod_common/limits_preflight.sh"
    r = subprocess.run(["bash", str(pre), str(RUNNER)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_the_frozen_record_matches_and_covers_what_a_fresh_interpreter_loads():
    # most probable failure: a file changed after its record, or a stage imports a file the
    # record leaves out
    import c2_pod_common as PC

    got = PC.frozen_ok(CK.FROZEN.name)
    assert got["ok"], got
    rec = json.loads(CK.FROZEN.read_text())["sha256"]
    assert CK.closure() <= set(rec), CK.closure() - set(rec)


ORDER = [
    "selftest",
    "frozen_ok(",
    "--stage renders",
    "--stage adapter",
    "--stage serve --part up",
    "--stage serve_check",
    "--stage server_ok",
    "--stage gate",
    "--stage smoke --session",
    "--stage project --session",
    "run $EP --stage loops --session",
    "--stage serve --part down",
    'stop "all stages run"',
]


def test_the_runner_runs_its_stages_in_order():
    # most probable failure: the adapter's hash or its gate moves after the server's first loop,
    # or the projection after the loops
    txt = RUNNER.read_text()
    pos = [txt.rindex(m) for m in ORDER]
    assert pos == sorted(pos), dict(zip(ORDER, pos))
    assert (
        "terminal_watchdog" in txt and "limits_init" in txt and 'C2_SERVE_EXTRA="gpcn=$ADIR"' in txt
    )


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
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "DEEPSTEER_TEST_SHARD"},
    )
    n_others = sum("::" in x for x in r.stdout.splitlines())
    txt = RUNNER.read_text()
    files = re.search(r'^TESTS="([^"]+)"', txt, re.M).group(1).split()
    floor = int(re.search(r"^GATE_FLOOR=(\d+)", txt, re.M).group(1))
    assert files == ["tests/scripts/test_c2_n_eval.py", "tests/scripts/test_session_limits.py"]
    assert n_others > 0 and floor == n_others + here, (n_others, here, floor)


def test_the_launcher_checks_its_records_and_syncs_the_banked_adapter():
    # most probable failure: a pod provisioned with the checks or the adapter hash unchecked,
    # existing rows, a fallback provider, or the adapter left out of the sync list
    txt = LAUNCHER.read_text()
    for m in (
        "data/c2_n_eval_checks_v1.json",
        '--preflight "$S"',
        "runner_line",
        'grep -qF "$LINE"',
        "limits_preflight.sh",
        "TNR_PRICE=1.18",
        'TNR_FALLBACK=""',
        "already holds",
        "CST_SESSION=$S",
        "RESULTS_SUBPATH=outputs/c2_n_eval/s$S",
        "REMOTE_SCRIPT=$G/runpod/remote_c2_n_eval.sh",
    ):
        assert m in txt, m
    sync = re.search(r'^export SYNC_OUTPUTS="(.+)"$', txt, re.M).group(1)
    assert "adapter_model.safetensors" in sync and "$HF" in sync
    assert "HF=outputs/c2_n_train/run/parity/hf_gpcn_targets.json" in txt


@pytest.mark.host_side
def test_the_48_families_never_entered_development():
    # most probable failure: an 8-gram unique to the sealed families sits in a training or retain
    # text, including a historical tool call's arguments
    o = CK.overlap()
    if not o["available"]:
        pytest.skip("the Stage B training and retain inputs are gitignored")
    assert o["passes"] and o["shared"] == 0 and o["index_8grams_with_tool_call_arguments"] > 0


@pytest.mark.host_side
def test_the_preflight_passes_on_the_mac():
    # most probable failure: the launcher refuses a valid launch, or passes a wrong adapter
    if not E.ADAPTER_DIR.exists():
        pytest.skip("the banked adapter is gitignored")
    assert CK.preflight(1) == []


_STAND = r"""
import os, sys
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--out") + 1])
stage = a[a.index("--stage") + 1] + (" " + a[a.index("--part") + 1] if "--part" in a else "")
with open(out / "stages.log", "a") as w:
    w.write(stage + "\n")
f = os.environ["C2_TEST_FAIL"]
if stage == f.split(":")[0]:
    sys.exit(int(f.split(":")[1]) if ":" in f else 1)
"""
FULL = [
    "renders",
    "adapter",
    "serve up",
    "serve_check",
    "server_ok",
    "gate",
    "smoke",
    "project",
    "loops",
    "serve down",
]


@pytest.mark.host_side
@pytest.mark.parametrize("fail", ["-", "renders", "adapter", "gate", "smoke", "smoke:2", "project"])
def test_the_runner_bails_before_the_loops(tmp_path, fail):
    # most probable failure: a wrong adapter, a failed gate, smoke or projection is read as an
    # ordinary stage failure and the runner goes on to the loops
    stand = tmp_path / "stand.py"
    stand.write_text(_STAND)
    repo, out = tmp_path / "repo", tmp_path / "out"
    repo.mkdir()
    out.mkdir()
    env = dict(os.environ) | {
        "C2_RUNNER_TEST": "1",
        "CST_SESSION": "1",
        "REPO_DIR": str(repo),
        "C2_TEST_OUT": str(out),
        "C2_TEST_START": str(int(time.time())),
        "LIMITS_POLL_S": "1",
        "C2_TEST_TP": str(stand),
        "C2_TEST_PATTERN": str(stand),
        "C2_TEST_FAIL": fail,
    }
    r = subprocess.run(["bash", str(RUNNER)], env=env, capture_output=True, text=True, timeout=90)
    got = [x for x in (out / "stages.log").read_text().split("\n") if x]
    assert r.returncode == 0 and (repo / ".session_done").exists(), r.stdout[-1500:]
    if fail == "-":
        assert got == FULL and "all stages run" in r.stdout
        return
    assert "loops" not in got
    if fail == "smoke:2":
        assert "tool execution not demonstrated in smoke" in r.stdout
