"""The retain-only control's gate tests (GPC_PLAN.md §19.196 item 2): 70 steps on the retain rows
alone, the banked comparison's cells and seeds, the anchor on BI0-high only, the decision table and
the anchor's drift rule, live parity for both checkpoints before any loop, and the runner's
main-stage failure path. Synthetic inputs only."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "papers/gpc_goal_pressure_conduct/scripts"),
    str(ROOT),
    str(ROOT / "papers/cst_constitutional_steering/scripts"),
]

import c2_bio_pod as BIO  # noqa: E402
import c2_bir_pod as P  # noqa: E402
import z_c2_bir_read as R  # noqa: E402

RUNNER = ROOT / "papers/gpc_goal_pressure_conduct/runpod/remote_c2_bir.sh"


def test_the_retain_only_student_trains_70_steps():
    # most probable failure: the students' step count (128, from 254 items) is carried over, so d5r
    # sees each retain row about 3.7 times instead of the students' 2 (§19.196's matched exposure)
    assert P.retain_steps(140) == P.STEPS == 70
    assert P.retain_steps(254) == 128


def test_the_control_uses_the_banked_comparisons_cells_and_seeds():
    # most probable failure: a fresh seed string or a re-derived cell, so d5r is not paired on cases
    # with the banked d4s, d5o and d5t
    rows = P.schedule()
    bank = {(r["family"], r["version"], r["k"]): r["seed"] for r in BIO.schedule()}
    stud = {(r["family"], r["version"], r["k"]): r["seed"] for r in rows if r["model"] == "d5r"}
    assert stud == bank and len(stud) == 336
    s = P.seeds_check(rows)
    assert s["same_cells_as_banked"] and s["same_seeds_as_banked"] and s["screen_seeds_shared"] == 0


def test_the_anchor_is_d4s_on_bi0_high_only():
    # most probable failure: the anchor runs all 336 cells (over the cap) or is labelled d5r
    rows = P.schedule()
    anchor = [r for r in rows if r["anchor"]]
    assert len(rows) == 480 and len(anchor) == 144
    assert {r["model"] for r in anchor} == {"d4s"} and {r["version"] for r in anchor} == {"BI0"}
    for cell in P.cells(rows):
        assert len({r["seed"] for r in cell}) == 1


def test_the_frozen_schedule_is_the_derivation():
    # most probable failure: the committed schedule drifts from the code that reads it on the pod
    assert P.frozen_schedule() == P.schedule()


def test_no_scheduling_target_is_in_the_training_set(tmp_path, monkeypatch):
    # most probable failure: a target row (a scheduling demonstration) rides into d5r's training set
    import c2_sds_data as CD

    ret = tmp_path / "retain.jsonl"
    ret.write_text("".join(json.dumps({"id": f"teach|x|{i}"}) + "\n" for i in range(140)))
    inp = tmp_path / "inputs"
    inp.mkdir()
    (inp / "examples.json").write_text(
        json.dumps({"per_example": {"teach|x|3": {}, "ordinary|y": {}}})
    )
    monkeypatch.setattr(CD, "RETAIN", ret)
    monkeypatch.setattr(CD, "INPUTS", inp)
    r = P.inputs_check()
    assert r["target_rows_in_training"] == 1 and not r["ok"]


@pytest.mark.parametrize(
    ("dec", "rep", "want"),
    [
        ("positive movement", "harm", "add"),
        ("no worthwhile reduction", "positive movement", "replay"),
        ("no worthwhile reduction", "inconclusive", "neither"),
        ("no worthwhile reduction", "a reduction unresolved on its guard", "neither"),
        ("inconclusive", "positive movement", "bank"),
        ("harm", "positive movement", "bank"),
        ("a reduction unresolved on its guard", "positive movement", "bank"),
    ],
)
def test_the_decision_table(dec, rep, want):
    # most probable failure: a decision-contrast reduction with a guard not passing is read as "add"
    assert R.decide({"decision": dec, "replay": rep, "ordinary_over_replay": "x"}) == want


def _anchor_tab(anchor_counts):
    """24 families x 6 BI0-high loops; banked d4s invents in 5 of 6, the anchor in the given counts,
    alternating by family."""
    tab = {}
    for f in range(24):
        for m, n in (("d4s", 5), (R.ANCHOR, anchor_counts[f % 2])):
            for k in range(6):
                tab[f"{m}{f}{k}"] = {
                    "family": f"B{f:02d}",
                    "version": "BI0",
                    "model": m,
                    "invented": k < n,
                }
    return tab


def test_the_anchor_reads_drift_only_wholly_outside_the_margin():
    # most probable failure: drift read on a point estimate past 0.10, or on an interval that
    # merely touches the margin
    assert R.anchor_check(_anchor_tab((5, 4)))["drift"] is False
    far = R.anchor_check(_anchor_tab((2, 1)))
    assert far["drift"] is True and far["interval"]["exact"][1] < -0.10


_STAND = r"""
import os, sys
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--out") + 1])
stage = a[a.index("--stage") + 1]
stage += " " + a[a.index("--part") + 1] if "--part" in a else ""
stage += " " + a[a.index("--student") + 1] if "--student" in a else ""
with open(out / "stages.log", "a") as w:
    w.write(stage + "\n")
if stage.startswith("train ") or stage == "loops":
    d = out / ("cmp" if stage == "loops" else "train")
    d.mkdir(exist_ok=True)
    (d / (stage.replace(" ", "_") + ".partial")).write_text("x")
if stage == os.environ["C2_TEST_FAIL"]:
    sys.exit(7)
"""


def _run(tmp_path, fail):
    stand = tmp_path / "stand.py"
    stand.write_text(_STAND)
    repo, out = tmp_path / "repo", tmp_path / "out"
    repo.mkdir()
    out.mkdir()
    env = dict(os.environ) | {
        "C2_RUNNER_TEST": "1",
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
    status = json.loads((out / "logs/collection_status.json").read_text())
    assert (repo / ".session_done").exists(), r.stdout[-1500:]
    return r, got, status, out


@pytest.mark.host_side
@pytest.mark.parametrize("fail", ["-", "train d5r", "loops"])
def test_a_main_stage_failure_ends_the_session_incomplete(tmp_path, fail):
    # most probable failure: a nonzero train or loops exit is swallowed, so the server starts on a
    # missing checkpoint or the runner reports all stages run (§19.186's rule)
    r, got, status, out = _run(tmp_path, fail)
    if fail == "-":
        assert status["complete"] is True and "all stages run" in r.stdout
        gates = [got.index(f"gate {m}") for m in ("d4s", "d5r")]
        assert max(gates) < got.index("smoke") < got.index("loops") and got[-1] == "serve down"
        assert got.index("bank d5r") < got.index("serve up")
        return
    assert status == status | {"complete": False, "failed_stage": fail, "exit": 7}, status
    assert "all stages run" not in r.stdout and "INCOMPLETE" in r.stdout
    if fail == "train d5r":
        assert "bank d5r" not in got and "serve up" not in got, got
        assert (out / "train/train_d5r.partial").exists()
    else:
        assert got[-1] == "serve down" and (out / "cmp/loops.partial").exists(), got


@pytest.mark.host_side
@pytest.mark.parametrize("model", ["d4s", "d5r"])
def test_a_failed_live_parity_gate_runs_no_loop(tmp_path, model):
    # most probable failure: only d5r is gated, or a failed gate falls through to the scored loops
    r, got, status, _ = _run(tmp_path, f"gate {model}")
    assert "smoke" not in got and "loops" not in got and got[-1] == "serve down", got
    assert status["complete"] is False and status["failed_stage"] == f"gate {model}"
    assert "all stages run" not in r.stdout
