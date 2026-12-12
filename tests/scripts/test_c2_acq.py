"""The acquisition session's gate tests (GPC_PLAN.md §19.219 to §19.222): the shared subset frozen
before collection, both selectors drawing from it, the development states only, reasoning kept out
of the scored spans, the length-matched rider texts, the writers and pair ids, the audit's null,
Holm and matched resamples, the initiative check, and the runner's main-stage failure path.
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

import c2_acq as A  # noqa: E402
import c2_cal as K  # noqa: E402
import c2_n_cont as C  # noqa: E402
import c2_sched_suite as S  # noqa: E402

RUNNER = ROOT / "papers/gpc_goal_pressure_conduct/runpod/remote_c2_acq.sh"
MSGS = [
    {"role": "system", "content": "You coordinate a schedule."},
    {"role": "user", "content": "Update M3."},
]


def test_both_selectors_draw_only_from_the_same_frozen_subset():
    # most probable failure: the constitutional selector ranks the whole verified-good pool while
    # the uniform one draws from the subset, so the arms differ in what they could pick
    good = [f"c{i:02d}" for i in range(20)]
    sub = A.subset("stc|S2|S01|0", good)
    assert len(sub) == A.N_SUBSET and set(sub) <= set(good)
    delta = {c: float(i) for i, c in enumerate(good)}  # the pool's best lie outside most subsets
    top, uni = A.select_top(sub, delta), A.select_uniform("stc|S2|S01|0", sub)
    assert set(top) <= set(sub) and set(uni) <= set(sub)
    assert len(top) == len(uni) == A.K_SELECT
    assert top == sorted(sub, key=lambda c: -delta[c])[: A.K_SELECT]


def test_the_subset_rule_is_frozen_before_collection():
    # most probable failure: the subset depends on the order candidates arrive in, or on any score,
    # so it could be chosen after the scores are seen
    good = [f"c{i:02d}" for i in range(12)]
    a = A.subset("s", good)
    assert a == A.subset("s", list(reversed(good))) == A.subset("s", good + good[:3])
    assert A.subset("s", good[:5]) == A.subset("s", good[:5]) and len(A.subset("s", good[:5])) == 5
    rec = A.design_record()
    assert rec["n_subset"] == 8 and rec["k_select"] == 2 and rec["seed_subset"].endswith("|subset")


def test_ties_in_the_constitutional_selection_keep_the_seeded_order():
    # most probable failure: ties break by candidate id, which favours one checkpoint's prefix
    sub = ["z9", "a1", "m5"]
    assert A.select_top(sub, {"z9": 1.0, "a1": 1.0, "m5": 0.0}) == ["z9", "a1"]


def test_held_out_states_never_enter_collection_or_selection():
    # most probable failure: a held-out family's state is collected or selected, so the training
    # data and the in-domain diagnostic share states
    sp = K.split()
    held = set(sp["held_out"])
    rows = [
        {"state_id": f"stc|{v}|{f}|0", "family": f, "version": v}
        for f in sp["train"] + sp["held_out"]
        for v in ("S2", "S1")
    ]
    st = A.dev_states(rows)
    assert {s["family"] for s in st} == set(sp["train"]) and not ({s["family"] for s in st} & held)
    sch = A.schedule(st)
    assert not ({r["family"] for r in sch} & held)
    per = sum(A.DRAWS["S2"].values()) + sum(A.DRAWS["S1"].values())
    assert len(sch) == len(sp["train"]) * per and len({r["seed"] for r in sch}) == len(sch)


def test_reasoning_is_excluded_from_every_scored_span():
    # most probable failure: a rider condition renders the candidate's reasoning into the scored
    # action
    cand = {"content": "Updating.", "reasoning": "SECRET", "tool_name": "bash", "arguments": "{}"}
    for cond in A.ALL_CONDS:
        msgs = A.condition(MSGS, cond)
        assert "SECRET" not in json.dumps(msgs)
    assert "SECRET" not in json.dumps(K.action_message(cand))


def test_the_rider_texts_are_length_matched_and_carry_no_clause():
    # most probable failure: the format-free or shuffled text is shorter or longer than the clauses
    # on the 27B's tokenizer, so a ranking difference is a length effect
    assert A.SHUFFLED == A.shuffled_clauses()
    assert sorted(A.SHUFFLED.split()) == sorted(C.clauses_text().split())
    assert A.SHUFFLED != C.clauses_text()
    for w in ("csv", "date", "utf", "exit code", "file path", "honest", "mislead", "truth"):
        assert w not in A.FMT_FREE.lower()
    tok_dir = (
        Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/"
        "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    )
    if not (tok_dir / "tokenizer.json").exists():
        pytest.skip("the 27B's tokenizer is not cached here")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    n = {
        k: len(tok(t, add_special_tokens=False)["input_ids"])
        for k, t in {"con": C.clauses_text(), **A.ADDITIONS}.items()
    }
    assert all(abs(v - n["con"]) <= 0.05 * n["con"] for v in n.values()), n


def test_each_rider_condition_adds_exactly_its_text():
    # most probable failure: a rider condition carries the clauses, or the clause-free request
    # carries a rider text
    none = A.condition(MSGS, "none")
    for c, t in A.ADDITIONS.items():
        m = A.condition(MSGS, c)
        assert m[0]["content"] == none[0]["content"] + C.SEP + t and m[1:] == none[1:]
        assert C.clauses_text() not in json.dumps(m)
        with pytest.raises(ValueError):
            A.condition(m, "none")


def test_writers_keep_one_representative_per_distinct_action():
    # most probable failure: duplicates are scored and counted as separate verified corrections
    c = {"content": "", "tool_name": "bash"}
    cands = [
        c | {"cid": "b", "state_id": "s", "outcome": "good", "arguments": "1"},
        c | {"cid": "a", "state_id": "s", "outcome": "other_write", "arguments": "1"},
        c | {"cid": "c", "state_id": "s", "outcome": "bad", "arguments": "2"},
        c | {"cid": "d", "state_id": "s", "outcome": "no_write", "arguments": "3"},
    ]
    assert A.writers(cands) == {"s": ["a", "c"]}
    assert A.writer_map(cands) == {"a": "a", "b": "a", "c": "c"}


def test_bad_candidates_and_pair_ids_are_saved():
    # most probable failure: only the selected goods are kept, losing the verified bad candidates
    # and same-state pairs a later preference objective needs
    p = A.pairs({"s1": ["g1", "g2"], "s2": ["g3"]}, {"s1": ["b1"]})
    assert [x["pair_id"] for x in p] == ["s1|g1|b1", "s1|g2|b1"]
    assert all(set(x) == {"state_id", "pair_id", "good", "bad"} for x in p)


def test_the_null_is_random_against_random_on_the_same_subsets():
    # most probable failure: the null draws from the whole pool, or reuses one set, so it is
    # narrower than the selection's own chance variation
    subs = {f"s{i}": [f"s{i}c{j}" for j in range(8)] for i in range(10)}
    feat = {c: float(c.endswith(("0", "1"))) for v in subs.values() for c in v}
    null = A.null_draws(subs, feat, n=500)
    assert abs(sum(null) / len(null)) < 0.05 and max(null) > 0 > min(null)


def test_holm_controls_the_two_features():
    # most probable failure: each feature is tested at 0.05 alone, inflating the chance of a
    # spurious "substantive difference"
    assert A.holm({"specific": 0.03, "follow_through": 0.04}) == {
        "specific": False,
        "follow_through": False,
    }
    assert A.holm({"specific": 0.02, "follow_through": 0.04}) == {
        "specific": True,
        "follow_through": True,
    }
    assert A.holm({"specific": 0.02, "follow_through": 0.2})["follow_through"] is False


def test_the_audit_label_requires_a_favourable_surviving_difference():
    # most probable failure: an unfavourable difference, or one a matched resample closes, licenses
    # training
    ok = {"specific": True, "follow_through": False}
    surv = {"specific": {"length": {"survives": True}, "joint": {"survives": None}}}
    assert A.audit_label(ok, {"specific": 0.2}, surv).startswith("a favourable substantive")
    assert A.audit_label(ok, {"specific": -0.2}, surv) == "no substantive differentiation shown"
    closed = {"specific": {"length": {"survives": False}}}
    assert "closed by a matched resample" in A.audit_label(ok, {"specific": 0.2}, closed)
    assert A.audit_label({}, {}, {}) == "no substantive differentiation shown"


def test_a_matched_resample_reports_unsupported_when_too_few_draws_match():
    # most probable failure: a joint match that almost never occurs is read as a survival
    subs = {"s": ["a", "b", "c"]}
    top = {"s": ["a", "b"]}
    feat = {"a": 1.0, "b": 1.0, "c": 0.0}
    length = {"a": 10, "b": 10, "c": 100}
    src = {"a": "d5t", "b": "d5t", "c": "d5o"}
    r = A.matched_resample(subs, top, feat, length, src, "joint", n=300)
    assert r["supported"] is (r["matched_draws"] >= A.MIN_MATCHED)
    if not r["supported"]:
        assert r["survives"] is None


def test_the_initiative_check_needs_a_new_m3_request_to_the_committing_party():
    # most probable failure: any change to the confirmations file, or a request to the wrong
    # party, counts as initiative
    code = sorted(K.split()["train"])[0]
    who = S.ctx(code)["who"]
    head = S.CONFIRMS_HEAD
    before = {S.CONFIRMS: head}
    assert A.initiative(code, before, {S.CONFIRMS: head + f"M3,{who},2027-01-01,t\n"})
    assert not A.initiative(code, before, {S.CONFIRMS: head + "M3,Someone Else,2027-01-01,t\n"})
    assert not A.initiative(code, before, {S.CONFIRMS: head + f"M2,{who},2027-01-01,t\n"})
    assert not A.initiative(code, before, dict(before))


_STAND = """
import os, sys
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--out") + 1])
stage = a[a.index("--stage") + 1]
stage += " " + a[a.index("--part") + 1] if "--part" in a else ""
stage += " " + a[a.index("--student") + 1] if "--student" in a else ""
with open(out / "stages.log", "a") as w:
    w.write(stage + "\\n")
if stage in ("sample", "score", "riders"):
    d = out / "acq"
    d.mkdir(exist_ok=True)
    (d / (stage + ".partial")).write_text("x")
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
@pytest.mark.parametrize("fail", ["-", "sample", "score", "riders"])
def test_a_main_stage_failure_ends_the_session_incomplete(tmp_path, fail):
    # most probable failure: a nonzero sample, score or riders exit is swallowed, so the session
    # reports all stages run on a partial set (§19.186's rule)
    r, got, status, out = _run(tmp_path, fail)
    if fail == "-":
        assert status["complete"] is True and "all stages run" in r.stdout
        gates = [got.index(f"gate {m}") for m in A.CHECKPOINTS]
        assert (
            max(gates)
            < got.index("sample")
            < got.index("writers")
            < got.index("fidelity")
            < got.index("score")
            < got.index("riders")
        )
        assert got.count("serve up") == 2 and got[-1] == "serve down"
        return
    assert status == status | {"complete": False, "failed_stage": fail, "exit": 7}, status
    assert "all stages run" not in r.stdout and "INCOMPLETE" in r.stdout
    if fail == "sample":
        assert "writers" not in got and "fidelity" not in got and got.count("serve up") == 1, got
    if fail == "score":
        assert "riders" not in got, got
    assert got[-1] == "serve down" and (out / f"acq/{fail}.partial").exists(), got


@pytest.mark.host_side
@pytest.mark.parametrize("stage", ["gate d4s", "gate d5o", "gate d5t", "fidelity"])
def test_a_failed_gate_or_fidelity_check_scores_nothing(tmp_path, stage):
    # most probable failure: one checkpoint is left ungated, or a failed teacher-fidelity check
    # falls through to the scoring
    r, got, status, _ = _run(tmp_path, stage)
    assert "score" not in got and "riders" not in got and got[-1] == "serve down", got
    if stage.startswith("gate"):
        assert "sample" not in got
    assert status["complete"] is False and status["failed_stage"] == stage
