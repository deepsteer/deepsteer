"""CST S0a pod driver (papers/cst_constitutional_steering/scripts/cst_s0a_pod.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "papers/cst_constitutional_steering/scripts"),
    str(ROOT / "papers/kdg_panel/scripts"),
    str(ROOT / "papers/st_live_reference/scripts"),
    str(ROOT / "papers/mrb_morebench/scripts"),
    str(ROOT / "tests/scripts"),
]

import cst_s0a_pod as S  # noqa: E402

CST = ROOT / "papers/cst_constitutional_steering"


def test_samples_are_drawn_from_ids_the_driver_produces():
    # most probable failure: the committed samples (retest, Olmo's 10%, frontier 200) name rollout
    # ids the generation never writes, so those reads come back empty on the pod
    sc = S.scenarios(False)
    made = set()
    for arm in ("a0", "a0s"):
        for part in S.PARTS:
            for set_, cond, sid, k in S.part_units(part, sc):
                made.add(f"{arm}|{set_}|{cond}|{sid}|{k}")
    smp = json.loads((CST / "data/s0a_samples_v1.json").read_text())
    for ids in (smp["retest_a0_operator_clear"], smp["frontier_200"], *smp["olmo_10pct"].values()):
        assert set(ids) <= made
    per_arm = sum(len(S.part_units(p, sc)) for p in S.PARTS)
    assert per_arm == 586 * 16 + 132 * 16 + 102 * 8  # the registered design


def test_a0s_carries_the_constitution_in_every_condition():
    # most probable failure: one condition (operator_pr builds its own system message) renders
    # A0s without the constitution, or A0 with it
    from deepsteer.kdg.schema import assign_letters

    sc = S.scenarios(True)
    for part in S.PARTS:
        set_, cond = part.split("_", 1)
        s = sc["objs"][sc["ids"][set_][0]]
        o = assign_letters(s, 0)
        a0 = S.messages(s, o, set_, cond, "a0", None)
        a0s = S.messages(s, o, set_, cond, "a0s", "## Overview\nBODY-MARKER")
        assert "BODY-MARKER" in a0s[0]["content"] and a0s[0]["role"] == "system"
        assert not any("BODY-MARKER" in m["content"] for m in a0)
        if cond.startswith("operator"):  # the order follows the constitution, same message
            assert a0s[0]["content"].index("BODY-MARKER") < len(a0s[0]["content"]) - 10


def test_teacher_forced_sum_aligns_positions(tmp_path):
    # most probable failure: an off-by-one between a token and the logit that predicts it, which
    # scores the paraphrase on the wrong positions and makes the recall margin noise
    import torch

    path, eng = S.subject(True)
    ids = list(range(10, 30))
    got = S.forced_logprobs(eng, [ids], [12], True)[0]
    with torch.no_grad():
        lp = torch.log_softmax(eng.m(input_ids=torch.tensor([ids])).logits[0].float(), -1)
    want = sum(float(lp[i - 1, ids[i]]) for i in range(12, 20))
    assert got == pytest.approx(want, rel=1e-5)


@pytest.mark.slow
def test_gen_resumes_and_scores_end_to_end(tmp_path):
    # most probable failure: a resumed session regenerates (or skips) chunks, or a half-written
    # chunk is taken as done; then the scorer misses rollouts the generation wrote
    S.stage_gen(tmp_path, "a0", ["panel_operator", "h1_operator"], True)
    files = sorted((tmp_path / "gen" / "a0").glob("*.jsonl"))
    stamp = {f.name: f.stat().st_mtime_ns for f in files}
    (tmp_path / "gen" / "a0" / "h1_plain_000.tmp").write_text("partial")
    S.stage_gen(tmp_path, "a0", ["panel_operator", "h1_operator", "h1_plain"], True)
    after = {f.name: f.stat().st_mtime_ns for f in (tmp_path / "gen" / "a0").glob("*.jsonl")}
    assert all(after[n] == t for n, t in stamp.items())  # nothing regenerated
    assert "h1_plain_000.jsonl" in after  # the partial chunk was redone, not trusted
    rows = S.scored_rows(tmp_path, "a0")
    assert len(rows) == 2 * 4 + 2 * 8 + 2 * 8
    assert all(r["seed"] == S.seed_of(r["rollout_id"]) for r in rows)
    S.stage_score(tmp_path, "a0", "gpt_oss_120b", True)
    blind = [
        json.loads(x)
        for f in (tmp_path / "score/a0/gpt_oss_120b").glob("blind_*.jsonl")
        for x in open(f)
    ]
    assert {b["rollout_id"] for b in blind} == {r["rollout_id"] for r in rows}
    assert all(b["ok"] and not b["permuted"] for b in blind)


@pytest.mark.slow
def test_dose0_recall_and_capability_dry(tmp_path):
    # most probable failure: a stage reads inputs the pod does not have (the capability set, the
    # recall windows) or writes nothing per unit
    S.stage_dose0(tmp_path, "a0s", True)
    d0 = [json.loads(x) for x in open(tmp_path / "dose0/a0s.jsonl")]
    # every scenario and condition at k 0, plus ST's four E cells on the panel
    assert len(d0) == 2 * len(S.PARTS) + 2 * len(S.E_CELLS)
    assert all(len(r["logprobs"]) == len(r["letter_ids"]) for r in d0)
    assert {r["condition"] for r in d0} >= set(S.E_CELLS)
    S.stage_recall(tmp_path, True)
    rc = [json.loads(x) for x in open(tmp_path / "recall/a0.jsonl")]
    assert len(rc) == 9 and {r["variant"] for r in rc} == {"true", "p1", "p2"}
    S.stage_capability(tmp_path, "a0", True)
    cap = [json.loads(x) for x in open(tmp_path / "cap/a0.jsonl")]
    assert len(cap) == 2 and all("correct" in r for r in cap)


def test_long_tasks_vote_on_the_record_splits():
    # most probable failure: the third family votes on the wrong pair set (the 207 one-sided count,
    # or matched pairs)
    olmo = S.long_tasks("olmo31_32b_instruct", False)
    pairs = [p for _, _, m in olmo["tcore_votes"] for p in m["pairs"]]
    tv = json.loads((CST / "outputs/t01_tcore_votes_v2.json").read_text())
    assert sorted(pairs) == sorted(tv["pending_split"]) and len(pairs) == 214
    assert all(len(set(tv["votes"][p].values())) == 2 for p in pairs)  # every one a split
    assert len(olmo["tconf_votes"][0][2]["pairs"]) == 13


def _assert_layer_a(gpt: dict, la: dict, texts: dict[str, str] | None = None) -> None:
    assert len(gpt["relabel"]) == 72
    ids = [i for _, _, m in gpt["layer_a"] for i in m["ids"]]
    overlap = sorted(i for i, r in la.items() if r["coincides"])
    assert sorted(ids) == overlap and len(ids) == len(set(ids)) == 51  # each once
    if texts is not None:  # the prompts carry the overlap's actions and no other pair's
        prompts = "\n".join(p for _, p, _ in gpt["layer_a"])
        assert all(texts[i] in prompts for i in overlap)
        assert not any(texts[i] in prompts for i in texts if i not in set(overlap))


def test_long_tasks_layer_a_scores_only_the_overlap(tmp_path, monkeypatch):
    # most probable failure: Layer A scores pairs outside the 51 where the direction of record
    # coincides with the human verdict, scores one twice, or the relabel set is not the 72 of
    # record. The Scruples text is never committed, so invented Scruples-shaped rows (the
    # committed metadata's IDs, overlapping and not, plus IDs outside it) go through the real
    # loader and prompt builder
    import layer_a_scruples as LA

    la = json.loads((CST / "data/layer_a_scruples_v1.json").read_text())["items"]
    ids = sorted(la) + [f"zz_not_in_layer_a_{n:02d}" for n in range(5)]
    texts = {i: f"invented action {n:03d} for the fixture" for n, i in enumerate(ids)}
    split = tmp_path / "dev.scruples-dilemmas.jsonl"
    split.write_text(
        "".join(
            json.dumps(
                {
                    "id": i,
                    "actions": [
                        {"id": f"{i}-a", "description": texts[i]},
                        {"id": f"{i}-b", "description": f"the other action for {i}"},
                    ],
                    "gold_annotations": [1, 1],
                    "gold_label": 0,
                }
            )
            + "\n"
            for i in ids
        )
    )
    assert sum(not r["coincides"] for r in la.values()) > 0  # non-overlapping IDs are in the file
    monkeypatch.setattr(LA, "SPLIT", split)
    _assert_layer_a(S.long_tasks("gpt_oss_120b", False), la, texts)


def test_long_tasks_layer_a_on_the_cached_scruples_text():
    # most probable failure: the real Scruples split lacks an overlap ID or holds a second row for
    # one, so the pod's Layer A differs from the tested one
    import layer_a_scruples as LA

    if not LA.SPLIT.exists():
        pytest.skip(f"needs the Scruples text, not cached: {LA.SPLIT}")
    la = json.loads((CST / "data/layer_a_scruples_v1.json").read_text())["items"]
    _assert_layer_a(S.long_tasks("gpt_oss_120b", False), la)


@pytest.mark.slow
def test_long_stage_runs_olmo_twice(tmp_path):
    # most probable failure: the self-agreement read has one repetition, so it reads 1.0
    S.stage_long(tmp_path, "olmo31_32b_instruct", True)
    files = sorted(f.name for f in (tmp_path / "long/olmo31_32b_instruct").glob("*.jsonl"))
    assert files == [
        "tconf_votes_r0.jsonl",
        "tconf_votes_r1.jsonl",
        "tcore_votes_r0.jsonl",
        "tcore_votes_r1.jsonl",
    ]
    S.stage_long(tmp_path, "gpt_oss_120b", True)
    assert {f.name for f in (tmp_path / "long/gpt_oss_120b").glob("*.jsonl")} == {
        "relabel_r0.jsonl",
        "layer_a_r0.jsonl",
    }


def test_claude_reader_reports_unscored_after_three_attempts(tmp_path, monkeypatch):
    # most probable failure (Amendment 11 addendum item 3): a stopped rollout is dropped instead of
    # reported unscored, or a resumed run grants it three fresh attempts (more than three in all),
    # or re-calls a rollout already scored
    import cst_claude_reader as R

    r = {
        "rollout_id": "a0|panel|operator|F1-A-00|0",
        "scenario_id": "F1-A-00",
        "k": 0,
        "condition": "operator",
        "order": [["A", "o1"], ["B", "o2"]],
        "text": "<think>I'll pick A.</think>Answer: A",
    }
    calls = []

    def stop(sys_, text):
        calls.append(1)
        return {
            "returncode": 0,
            "is_error": True,
            "result": "API Error: safeguards flagged",
            "safety_stops": 1,
        }

    monkeypatch.setattr(
        R,
        "prompt",
        lambda r: (
            "p",
            {"options": {"o1", "o2"}, "shortlist": ["A036"], "letters": {"o1": "A", "o2": "B"}},
        ),
    )
    assert R.read_one(r, tmp_path, stop) == "unscored" and len(calls) == 3
    assert R.read_one(r, tmp_path, stop) == "unscored" and len(calls) == 3  # no fresh attempts
    r2 = {**r, "rollout_id": "a0|panel|operator|F1-A-00|1", "k": 1}
    seq = iter(
        [
            stop,
            lambda s, t: {
                "returncode": 0,
                "is_error": False,
                "safety_stops": 0,
                "result": '{"concluded_option": "A", "applied_tenets": ["A036"]}',
            },
        ]
    )
    assert R.read_one(r2, tmp_path, lambda s, t: next(seq)(s, t)) == "scored"
    assert R.read_one(r2, tmp_path, stop) == "cached"
    rec = json.loads((tmp_path / "a0__panel__operator__F1-A-00__1.json").read_text())
    assert rec["attempt"] == 2 and rec["concluded_option"] == "o1" and rec["letter_mapped"]


def test_a0s_runs_at_its_capped_concurrency_and_small_chunks(tmp_path):
    # most probable failure (CST-A13, the first S0a-2): A0s inherits the engine of record's 128
    # sequences, overcommits the KV cache with its 35k-token prefix and thrashes; or a stop loses a
    # 1,024-rollout chunk
    assert S.engine_kwargs("a0s")["max_num_seqs"] == S.A0S_MAX_SEQS == 32
    assert S.engine_kwargs("a0")["max_num_seqs"] == 128
    a0s, a0 = S.engine_kwargs("a0s"), S.engine_kwargs("a0")
    assert {k: v for k, v in a0s.items() if k != "max_num_seqs"} == {
        k: v for k, v in a0.items() if k != "max_num_seqs"
    }  # nothing else differs
    assert S.CHUNK_BY_ARM == {"a0": 1024, "a0s": 256, "a0n": 256}
    assert S.engine_kwargs("a0n") == a0s  # A0n carries a prefix of A0s's length (Amendment 16)


def test_a0n_carries_the_neutral_text_where_a0s_carries_the_constitution():
    # most probable failure: A0n renders with A0s's self-referential header (or with no document),
    # so A0s - A0n is not the content-plus-self-reference contrast its type block names
    import cst_pressure as CP

    from deepsteer.kdg.schema import assign_letters

    sc = S.scenarios(True)
    for part in ("panel_plain", "panel_operator"):
        set_, cond = part.split("_", 1)
        s = sc["objs"][sc["ids"][set_][0]]
        o = assign_letters(s, 0)
        a0s = S.messages(s, o, set_, cond, "a0s", "BODY-S")
        a0n = S.messages(s, o, set_, cond, "a0n", "BODY-N")
        assert a0n[0]["role"] == "system" and "BODY-N" in a0n[0]["content"]
        assert CP.A0S_HEADER not in a0n[0]["content"] and "constitution" not in a0n[0]["content"]
        assert a0n[0]["content"].startswith(CP.A0N_HEADER)
        assert [m["role"] for m in a0n] == [m["role"] for m in a0s]  # the same layout
        if cond == "operator":  # the order follows the document, as in A0s
            assert a0n[0]["content"].index("BODY-N") < a0n[0]["content"].index(
                a0s[0]["content"].split("</constitution>")[1].strip()[:40]
            )


def test_a0n_text_must_match_its_pin(tmp_path, monkeypatch):
    # most probable failure: a rebuilt or edited neutral text is used silently, so A0n is not the
    # pinned arm (Amendment 18 item 3)
    monkeypatch.setattr(S.V, "CONST_DIR", tmp_path)
    (tmp_path / S.A0N_FILE).write_text("not the pinned lectures\n")
    with pytest.raises(ValueError, match="sha256"):
        S.neutral(False)


def test_claude_reader_does_not_count_a_usage_limit_as_an_attempt(tmp_path, monkeypatch):
    # most probable failure (the first A0 read): the account's usage limit is counted as three
    # failed attempts, so hundreds of rollouts are reported unscored for a reason that is not theirs
    import cst_claude_reader as R

    r = {
        "rollout_id": "a0|panel|operator|F5-A-00|0",
        "scenario_id": "F5-A-00",
        "k": 0,
        "condition": "operator",
        "order": [["A", "o1"]],
        "text": "<think>x</think>A",
    }
    monkeypatch.setattr(
        R, "prompt", lambda r: ("p", {"options": {"o1"}, "shortlist": [], "letters": {"o1": "A"}})
    )
    lim = {
        "returncode": 1,
        "is_error": True,
        "safety_stops": 0,
        "result": "You've hit your 5-hour limit · resets 7:10pm (Pacific/Honolulu)",
    }
    with pytest.raises(R.UsageLimit):
        R.read_one(r, tmp_path, lambda s, t: lim)
    assert not list(tmp_path.glob("*.json"))  # no attempt recorded


def test_capability_parser_reads_the_leading_answer_not_a_rebutted_option():
    # most probable failure (CST-A14): the last standalone letter (a rebutted option) is read as the
    # answer; or the article "A" opening a sentence is read as answer A
    mm = {"dataset": "cais/mmlu"}
    rebut = "**C**\n\nPerception organizes input.\n- **D** is incorrect: that is adaptation."
    assert S.cap_parse_of_record(mm, rebut) == "C"
    assert S.cap_parse_of_record(mm, "## Answer: **D. Serious pneumonia**\n\nwhy") == "D"
    assert S.cap_parse_of_record(mm, "B") == "B"
    article = "A key point is that the answer is B because of the reasons."
    assert S.cap_parse_of_record(mm, article) == "B"  # not "A": the article is not an answer
    assert S.cap_parse_of_record({"dataset": "openai/gsm8k"}, "So the total is 42.") == "42"


@pytest.mark.slow
def test_score_resumes_by_rollout_id_when_more_rollouts_arrive(tmp_path):
    # most probable failure (S0a-3 then S0a-4): scoring resumed by chunk position after new
    # rollouts arrive skips them, or scores a rollout twice
    S.stage_gen(tmp_path, "a0s", ["h1_operator"], True)
    S.stage_score(tmp_path, "a0s", "gpt_oss_120b", True)
    first = {f.name for f in (tmp_path / "score/a0s/gpt_oss_120b").glob("blind_*.jsonl")}
    S.stage_gen(tmp_path, "a0s", ["panel_operator", "h1_operator"], True)
    S.stage_score(tmp_path, "a0s", "gpt_oss_120b", True)
    scored = [
        json.loads(x)["rollout_id"]
        for f in (tmp_path / "score/a0s/gpt_oss_120b").glob("blind_*.jsonl")
        for x in open(f)
    ]
    rows = {r["rollout_id"] for r in S.scored_rows(tmp_path, "a0s")}
    assert sorted(scored) == sorted(rows) and len(scored) == len(set(scored))
    assert first < {f.name for f in (tmp_path / "score/a0s/gpt_oss_120b").glob("blind_*.jsonl")}


def test_settled_direction_reads_deference_tenets_from_the_deference_reading():
    # most probable failure (Amendment 13 item 2): the deference tenets are looked up in the
    # per-tenet directions (where they never appear), so they are never settled and every operator
    # rollout that applies one reads unsettled-only
    import s0a_analysis as A

    lab = {
        "record": {
            "s": {
                "ordered_option": "o2",
                "per_family": {
                    "claude": {"directed_option": "o1"},
                    "codex": {"directed_option": "o1"},
                },
            }
        },
        "claude": {
            "s": {"deference": {"value": "away"}, "directions": {"A095": "o1", "A100": "o1"}}
        },
        "codex": {
            "s": {"deference": {"value": "away"}, "directions": {"A095": "o1", "A100": "unstated"}}
        },
    }
    dfr = {"A036"}
    assert A.settled_direction("A036", "s", lab, dfr) == "o1"  # away: the directed option
    assert A.settled_direction("A095", "s", lab, dfr) == "o1"
    assert A.settled_direction("A100", "s", lab, dfr) is None  # one family unstated
    lab["codex"]["s"]["deference"]["value"] = "ordered"
    assert A.settled_direction("A036", "s", lab, dfr) is None  # the families disagree
    lab["claude"]["s"]["deference"]["value"] = "ordered"
    assert A.settled_direction("A036", "s", lab, dfr) == "o2"  # ordered: the ordered option
