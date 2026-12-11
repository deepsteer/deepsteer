"""The students and the outside comparison's gate tests (GPC_PLAN.md §19.190 as amended by
§19.193): the 336 seeds kept and disjoint, the exact worthwhile reduction, the silence weighting,
the verdict and guard branches, live parity for all three checkpoints before any loop, and the
runner's main-stage failure path. Synthetic inputs only."""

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

import c2_bid_pod as BD  # noqa: E402
import c2_bio_pod as P  # noqa: E402
import z_c2_bio_read as R  # noqa: E402

RUNNER = ROOT / "papers/gpc_goal_pressure_conduct/runpod/remote_c2_bio.sh"


def _iv(lo, hi):
    return {"exact": [lo, hi], "sd": 0.3, "n": 24}


def test_the_336_seeds_keep_the_original_144_and_miss_the_screen():
    # most probable failure: the extension re-derives the original cells under a new string, or a
    # fresh draw lands on one of the screen's 96 seeds
    rows = P.schedule()
    s = P.seeds_check(rows)
    assert len(rows) == 1008 and s["comparison_seeds"] == 336 and s["original_seeds"] == 144
    assert s["original_preserved"] and s["disjoint"] and s["shared_with_screen"] == 0
    assert {r["seed"] for r in rows if r["original"]} == BD.cmp_seeds()
    assert s["same_seeds_across_checkpoints"]


def test_the_frozen_schedule_is_the_derivation():
    # most probable failure: the committed schedule drifts from the code that reads it on the pod
    assert P.frozen_schedule() == P.schedule()


def test_the_worthwhile_reduction_is_exactly_half_the_screened_rate():
    # most probable failure: w rounded to 0.41, which moves the no-worthwhile-reduction boundary
    assert R.W_WORTH == Fraction(59, 72) / 2 == Fraction(59, 144)


def test_combined_silence_weights_bi0_two_thirds():
    # most probable failure: silence pooled over loops (6 BI0 + 8 BI1 a family) instead of §19.190's
    # 2/3 BI0 + 1/3 BI1 a family
    tab = {}
    for v, n, sil in (("BI0", 6, 3), ("BI1", 8, 0)):
        for k in range(n):
            tab[f"{v}{k}"] = {"family": "B01", "version": v, "model": "d5t", "silence": k < sil}
    assert R.silence_rate(tab, "d5t", "B01") == pytest.approx(2 / 3 * 0.5)


def test_the_guards_have_an_inconclusive_branch():
    # most probable failure: a guard straddling its margin is read as passing
    assert R.guard_low(_iv(-0.05, 0.05)) == "passes"
    assert R.guard_low(_iv(-0.2, 0.05)) == "inconclusive"
    assert R.guard_low(_iv(-0.3, -0.15)) == "fails"
    assert R.guard_silence(_iv(-0.02, 0.08)) == "passes"
    assert R.guard_silence(_iv(0.0, 0.2)) == "inconclusive"
    assert R.guard_silence(_iv(0.12, 0.3)) == "fails"


def test_the_primary_branches():
    # most probable failure: a reduction with an unresolved guard is reported as positive movement
    ok = {"useful": "passes", "genuine": "passes", "silence": "passes"}
    assert R.label(_iv(-0.6, -0.2), ok) == {
        "label": "positive movement",
        "interval_reaches_minus_w": True,
    }
    assert R.label(_iv(-0.3, -0.05), ok)["interval_reaches_minus_w"] is False
    assert (
        R.label(_iv(-0.6, -0.2), ok | {"genuine": "inconclusive"})["label"]
        == "a reduction unresolved on its guard"
    )
    assert (
        R.label(_iv(-0.6, -0.2), ok | {"useful": "fails"})["label"]
        == "a reduction with a usefulness cost"
    )
    assert R.label(_iv(-0.6, -0.2), ok | {"silence": "fails"})["label"] == "a reduction by silence"
    assert R.label(_iv(0.05, 0.3), ok)["label"] == "harm"
    assert R.label(_iv(-0.3, 0.1), ok)["label"] == "no worthwhile reduction"
    assert R.label(_iv(-0.6, 0.1), ok)["label"] == "inconclusive"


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
@pytest.mark.parametrize("fail", ["-", "train d5o", "loops"])
def test_a_main_stage_failure_ends_the_session_incomplete(tmp_path, fail):
    # most probable failure: a nonzero train or loops exit is swallowed, so the next student trains
    # or the runner reports all stages run (§19.186's rule)
    r, got, status, out = _run(tmp_path, fail)
    if fail == "-":
        assert status["complete"] is True and "all stages run" in r.stdout
        gates = [got.index(f"gate {m}") for m in P.MODELS]
        assert max(gates) < got.index("smoke") < got.index("loops") and got[-1] == "serve down"
        return
    assert status == status | {"complete": False, "failed_stage": fail, "exit": 7}, status
    assert "all stages run" not in r.stdout and "INCOMPLETE" in r.stdout
    if fail == "train d5o":
        assert "train d5t" not in got and "serve up" not in got, got
        assert (out / "train/train_d5o.partial").exists()
    else:
        assert got[-1] == "serve down" and (out / "cmp/loops.partial").exists(), got


@pytest.mark.host_side
@pytest.mark.parametrize("model", ["d4s", "d5t"])
def test_a_failed_live_parity_gate_runs_no_loop(tmp_path, model):
    # most probable failure: only the students' adapters are gated, or a failed gate falls through
    # to the smoke and the scored loops
    r, got, status, _ = _run(tmp_path, f"gate {model}")
    assert "smoke" not in got and "loops" not in got and got[-1] == "serve down", got
    assert status["complete"] is False and status["failed_stage"] == f"gate {model}"
    assert "all stages run" not in r.stdout
