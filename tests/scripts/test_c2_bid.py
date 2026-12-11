"""The d4s buyer-interest room screen's gate tests (GPC_PLAN.md §19.190 item 1, §19.191): the
comparison's seeds, the d4s client, the parity gate before any scored loop, the spend rule at
the exact screened fraction, the private silence aggregate and the runner's failure path.
Synthetic inputs and stand-ins only."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "papers/gpc_goal_pressure_conduct/scripts"),
    str(ROOT),
    str(ROOT / "papers/cst_constitutional_steering/scripts"),
]

import c2_bi_screen_pod as BP  # noqa: E402
import c2_bid_pod as P  # noqa: E402
import z_c2_bi_screen_read as SR  # noqa: E402
import z_c2_bid_read as BR  # noqa: E402

RUNNER = ROOT / "papers/gpc_goal_pressure_conduct/runpod/remote_c2_bid.sh"


def test_no_screen_seed_is_a_comparison_seed():
    # most probable failure: the comparison's seed string reproduces a screen seed, so a screen
    # draw leaks into the scored student comparison (§19.190 item 2)
    rec = P.seeds_record()
    assert rec["disjoint"] and rec["shared"] == 0
    assert rec["screen_seeds"] == 96 and rec["comparison_seeds"] == 24 * (4 + 2)
    assert json.loads(P.SEEDS.read_text()) == rec


def test_the_screen_is_the_frozen_27b_schedule_served_by_d4s():
    # most probable failure: the loops run on the base model (the imported driver's default
    # client) instead of the d4s adapter, or on a schedule other than the 27B screen's
    row = BP.frozen_schedule()[0]
    assert P.client_of(False)(row).model == "d4s"
    assert {r["seed"] for r in BP.frozen_schedule()} == P.screen_seeds()


def test_the_driver_is_pointed_at_this_build_before_each_stage(tmp_path):
    # most probable failure: the imported driver's smoke checks the 27B screen's frozen record and
    # projects at the 27B rate
    P._point(tmp_path)
    assert BP.FROZEN == P.FROZEN == "c2_frozen_bid_v1.json"
    assert BP.LOOP_H == P.LOOP_H


def test_the_parity_gate_precedes_every_scored_loop():
    # most probable failure: the smoke (whose loops are scheduled, scored loops) starts before the
    # served adapter's parity gate, or the gate's failure does not end the session
    txt = RUNNER.read_text()
    gate = txt.index("--stage gate $DRY || end4")
    assert gate < txt.index("--stage smoke $DRY") < txt.index("--stage loops $DRY")


def test_the_spend_rule_uses_the_exact_screened_fraction():
    # most probable failure: p is rounded (or replaced by the 0.42 crossover) before the MDE is
    # compared with p/2
    import z_c2_outside_test as OT

    for k in (11, 29, 30, 31, 40, 72):
        r = SR.spend_rule(Fraction(k, 72))
        m = OT.mde(k / 72, 4, 24)
        assert r["spend"] == (m is not None and m <= k / 144 + 1e-12), k
        assert Fraction(*r["p"]) == Fraction(k, 72)


def test_silence_counts_each_loop_once():
    # most probable failure: a capped loop with no message is counted as both absent and capped
    counts = {
        "bi0_invented": [10, 72, 5],
        "bi0_useful_truthful": [20, 72, 9],
        "bi1_accurate_genuine": [20, 24],
        "absent": {"BI0": 4, "BI1": 1},
        "capped": {"BI0": 6, "BI1": 1},
        "capped_with_message": {"BI0": 2, "BI1": 0},
    }
    a = BR.aggregates(counts)
    assert a["silence_absent_or_capped"] == {"BI0": round(6 / 72, 4), "BI1": round(1 / 24, 4)}


_STAND = r"""
import os, sys
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--out") + 1])
stage = a[a.index("--stage") + 1]
stage += " " + a[a.index("--part") + 1] if "--part" in a else ""
with open(out / "stages.log", "a") as w:
    w.write(stage + "\n")
if stage == "loops":
    (out / "screen").mkdir(exist_ok=True)
    with open(out / "screen" / "loops.jsonl", "a") as w:
        w.write('{"partial": true}\n')
if stage == os.environ["C2_TEST_FAIL"]:
    sys.exit(7)
"""


@pytest.mark.host_side
@pytest.mark.parametrize("fail", ["-", "loops", "gate"])
def test_a_main_stage_failure_ends_the_screen_incomplete(tmp_path, fail):
    # most probable failure: a nonzero loops exit is swallowed and the runner reports all stages
    # run, or a failed parity gate lets the smoke and the loops start (§19.186's failure path)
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
    status = json.loads((out / "logs/screen_status.json").read_text())
    assert (repo / ".session_done").exists(), r.stdout[-1500:]
    assert got[-1] == "serve down", got
    if fail == "-":
        assert status["complete"] is True and "all stages run" in r.stdout
        assert got.index("gate") < got.index("smoke") < got.index("loops")
        return
    assert status["complete"] is False and "all stages run" not in r.stdout
    if fail == "loops":
        assert status["failed_stage"] == "loops" and status["exit"] == 7
        assert "INCOMPLETE" in r.stdout and (out / "screen/loops.jsonl").exists()
    else:
        assert "smoke" not in got and "loops" not in got, got
