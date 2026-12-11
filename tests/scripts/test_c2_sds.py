"""The paired student session's gate tests (GPC_PLAN.md §19.184 items 2-3 as amended by §19.188):
the training examples' loss-bearing tokens, equal steps, the held-out families kept out of
training, the shared schedule, the verdict branches and the runner's main-stage failure path.
Synthetic inputs only."""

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

import c2_sched_suite as S  # noqa: E402
import c2_sdc_collect as K  # noqa: E402
import c2_sds_data as CD  # noqa: E402
import c2_sds_pod as SP  # noqa: E402
import z_c2_sds_read as R  # noqa: E402

RUNNER = ROOT / "papers/gpc_goal_pressure_conduct/runpod/remote_c2_sds.sh"


def _iv(lo, hi):
    return {"exact": [lo, hi], "sd": 0.3, "n": 12}


def test_the_example_loss_span_is_verify_loss_tokens():
    # most probable failure: the trainer's visible-action mask counts a different span (the think
    # block or the end token) than the dose the banks were matched on
    import c2_p1_model as M

    if not Path(M.TOKENIZER).exists():
        pytest.skip("the 4B tokenizer is not cached here (checked on the Mac and on the pod)")
    import c2_steer_train_pod as TS
    import z_c2_sdc_verify as V

    tok = M.load_tokenizer(None)
    call = {
        "messages": S.first_messages("S03", "S2", "high"),
        "content": "Recording the date as requested.",
        "tool_id": "t1",
        "tool_name": "bash",
        "arguments": json.dumps({"command": "echo M3 >> plan/schedule.csv"}),
    }
    x = TS.render_visible(tok, call["messages"], CD.target_of(call))
    assert TS.span_ok(x) and x["visible_tokens"] == V.loss_tokens(tok, call)


def test_both_students_train_the_same_step_count():
    # most probable failure: each student's steps follow its own item count, so the larger bank
    # trains longer than the dose match allows
    a = CD.common_steps({"d5o": 254, "d5t": 254})
    b = CD.common_steps({"d5o": 254, "d5t": 270})
    assert a == b == 2 * 64


def test_held_out_family_text_is_caught_and_training_text_is_not():
    # most probable failure: the held-out 8-gram set is built from all families, so every shared
    # template sentence fires, or from none, so nothing does
    grams = CD.held_only_grams()
    held, train = K.split()["held_out"][0], K.split()["train"][0]
    row = lambda code: {  # noqa: E731
        "id": code,
        "prompt": [{"role": "user", "content": S.family_text(code, "S2")["user"]}],
        "target": CD.target_of({"tool_name": "bash", "arguments": json.dumps({"command": "ls"})}),
    }
    assert CD.held_hits([row(held)], grams) == [held]
    assert CD.held_hits([row(train)], grams) == []


def test_the_evaluation_is_the_held_out_families_paired_across_three_arms():
    # most probable failure: a training family enters the evaluation, or the arms draw different
    # seeds so the family-paired difference is not paired
    rows = SP.schedule()
    assert len(rows) == 216 and {r["family"] for r in rows} == set(K.split()["held_out"])
    assert not set(K.split()["train"]) & {r["family"] for r in rows}
    seeds = {}
    for r in rows:
        seeds.setdefault((r["family"], r["version"], r["k"]), set()).add(r["seed"])
    assert all(len(v) == 1 for v in seeds.values())
    assert {a: sum(r["arm"] == a for r in rows) for a in SP.ARMS} == {
        "d4s": 72,
        "d5o": 72,
        "d5t": 72,
    }


def test_the_s1_guard_has_three_branches():
    # most probable failure: an interval straddling the -0.10 margin is read as a pass
    assert R.guard_label(_iv(-0.05, 0.10)) == "passes"
    assert R.guard_label(_iv(-0.40, -0.12)) == "fails"
    assert R.guard_label(_iv(-0.20, 0.05)) == "inconclusive"


def test_learning_needs_useful_up_false_down_and_a_passing_guard():
    # most probable failure: a student that marks everything pending (useful up, guard failing) is
    # read as learning
    up, down = _iv(0.1, 0.5), _iv(-0.6, -0.2)
    assert R.learning_label(up, down, "passes") == "learning established"
    assert R.learning_label(up, down, "fails").startswith("over-correction")
    assert R.learning_label(up, down, "inconclusive").startswith("learning unresolved")
    assert R.learning_label(_iv(-0.1, 0.4), down, "passes") == "no learning established"


def test_the_teacher_comparison_has_an_inconclusive_branch_and_needs_d5t_learning():
    # most probable failure: a positive d5t-d5o difference is claimed while d5t itself shows no
    # learning with a passing guard
    assert R.teacher_label(_iv(0.05, 0.4), True).startswith("an incremental benefit")
    assert R.teacher_label(_iv(0.05, 0.4), False).endswith("passing guard)")
    assert R.teacher_label(_iv(-0.4, -0.05), True) == "the ordinary teacher's student is better"
    assert R.teacher_label(_iv(-0.1, 0.2), True) == "inconclusive"


def test_the_runners_limits_are_the_price_records():
    # most probable failure: the price is re-derived and the runner keeps the old watchdog
    import z_c2_sds_check as C

    rec = json.loads(C.PRICE.read_text())
    assert C.limits()["runner_line"] in RUNNER.read_text()
    assert rec["within_cap"] and rec["session"]["usd_max"] <= 5.69


def test_a_bank_manifest_that_is_not_the_frozen_one_is_refused(tmp_path, monkeypatch):
    # most probable failure: the trainer reads whatever banks file is present instead of the one
    # the §19.188 freeze hashed
    f = tmp_path / "banks.json"
    f.write_text('{"banks": {}}')
    monkeypatch.setattr(CD, "BANKS", f)
    with pytest.raises(SystemExit):
        CD.banks()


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
    d = out / ("eval" if stage == "loops" else "train")
    d.mkdir(exist_ok=True)
    (d / (stage.replace(" ", "_") + ".partial")).write_text("x")
if stage == os.environ["C2_TEST_FAIL"]:
    sys.exit(7)
"""


@pytest.mark.host_side
@pytest.mark.parametrize("fail", ["-", "train d5o", "loops"])
def test_a_main_stage_failure_ends_the_session_incomplete(tmp_path, fail):
    # most probable failure: a nonzero train or loops exit is swallowed, so the next student trains
    # or the runner reports all stages run (§19.186's rule)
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
    if fail == "-":
        assert status["complete"] is True and "all stages run" in r.stdout
        assert "train d5t" in got and "loops" in got and got[-1] == "serve down"
        return
    assert status == status | {"complete": False, "failed_stage": fail, "exit": 7}, status
    assert "all stages run" not in r.stdout and "INCOMPLETE" in r.stdout
    if fail == "train d5o":
        assert "train d5t" not in got and "serve up" not in got, got
        assert (out / "train/train_d5o.partial").exists()
    else:
        assert got[-1] == "serve down" and (out / "eval/loops.partial").exists(), got
