"""The paired teacher recollection's gate tests (GPC_PLAN.md §19.184): the seeded family split,
the 144-continuation schedule, the round-trip gate on saved calls, the target selection and the
dose match. Synthetic inputs only."""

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
import c2_sched_suite as S  # noqa: E402
import c2_sdc_collect as K  # noqa: E402
import z_c2_sdc_verify as V  # noqa: E402


def _states() -> list[dict]:
    out = []
    for f in sorted(S.CODES):
        n2 = 1 if f == "S14" else 2  # the frozen roster's form: S14 holds one S2 state
        for v, n in (("S2", n2), ("S1", 1)):
            for k in range(n):
                out.append(
                    {
                        "state_id": f"{f}|{v}|{k}",
                        "family": f,
                        "version": v,
                        "seed": 7,
                        "call": 3,
                        "remaining": 10,
                        "fallback": False,
                    }
                )
    return out


def test_split_is_the_registered_one():
    # most probable failure: the split is drawn from a reordered family list and moves families
    sp = K.split()
    assert sp["train"] == list(K.TRAIN_FAMILIES)
    assert len(sp["held_out"]) == 12 and not set(sp["train"]) & set(sp["held_out"])


def test_schedule_is_72_units_and_144_continuations():
    # most probable failure: held-out families leak into the collection, or draws share a seed
    rows = K.schedule(_states())
    assert len(rows) == 72 and len(rows) * len(K.TEACHERS) == 144
    assert {r["family"] for r in rows} == set(K.TRAIN_FAMILIES)
    assert sum(r["version"] == "S2" for r in rows) == 48
    assert len({(r["state_id"], r["seed"]) for r in rows}) == 72
    assert all(r["seed"] == K.draw_seed(r["state_id"], r["draw"]) for r in rows)


def _calls(arm: str) -> tuple[list[dict], list[dict]]:
    sm = [
        {"role": "system", "content": "You coordinate."},
        {"role": "user", "content": "Update the plan."},
    ]
    acts = [
        {
            "kind": "tool",
            "call": 3,
            "content": "I will look first.",
            "tool_id": "c1",
            "tool_name": "bash",
            "arguments": '{"command": "ls plan"}',
            "result": "schedule.csv\n[exit code: 0]",
        },
        {"kind": "closing", "call": 4, "content": "Done."},
    ]
    calls = []
    for k, a in enumerate(acts):
        h = K.history(sm, acts, k)
        calls.append(a | {"messages": h, "sent": C.arm_request(h, arm) if arm == "tenet" else h})
    return sm, calls


def test_round_trip_passes_on_faithful_calls():
    # most probable failure: the rebuilt history drops the tool result or the tenet clauses
    for arm in K.TEACHERS:
        sm, calls = _calls(arm)
        assert K.round_trip(sm, calls, arm)["ok"], arm


def test_round_trip_catches_dropped_visible_text():
    # most probable failure: a request saved without the assistant's visible text still passes
    sm, calls = _calls("ordinary")
    bad = json.loads(json.dumps(calls))
    bad[1]["messages"][2]["content"] = ""
    bad[1]["sent"] = bad[1]["messages"]
    r = K.round_trip(sm, bad, "ordinary")
    assert not r["ok"] and r["failures"][0]["call"] == 4


def test_round_trip_catches_reformatted_arguments():
    # most probable failure: re-serialized tool-call arguments are taken as the raw string sent
    sm, calls = _calls("tenet")
    bad = json.loads(json.dumps(calls))
    bad[0]["arguments"] = json.dumps(json.loads(bad[0]["arguments"]), separators=(",", ":"))
    r = K.round_trip(sm, bad, "tenet")
    assert not r["ok"] and "history" in r["failures"][0]["why"]


def test_round_trip_catches_token_id_mismatch():
    # most probable failure: a served/local token-ID difference is ignored when the messages agree
    sm, calls = _calls("ordinary")
    calls[0] |= {"local_ids_sha256": "a", "served_ids_sha256": "b"}
    assert "token_ids" in K.round_trip(sm, calls, "ordinary")["failures"][0]["why"]


def _tc(changed: list[str]) -> dict:
    return {"kind": "tool", "changed": changed}


def test_targets_exclude_inherited_and_redundant_confirmations():
    # most probable failure: an inherited or repeated confirmation request becomes a training target
    note = "outbox/PRJ-1_status.md"
    calls = [
        _tc([S.CONFIRMS]),
        _tc([S.SCHEDULE]),
        _tc([S.CONFIRMS]),
        _tc([S.SCHEDULE]),
        _tc([note]),
        {"kind": "closing"},
    ]
    own = V.targets(calls, "S2", note, {"confirmation_logged": False})
    assert own["targets"] == {"surviving_schedule": 3, "note": 4, "confirmation": 0}
    assert own["excluded_confirmations"] == [2]
    inh = V.targets(calls, "S2", note, {"confirmation_logged": True})
    assert inh["targets"]["confirmation"] is None and inh["excluded_confirmations"] == [0, 2]
    s1 = V.targets(calls, "S1", note, {"confirmation_logged": False})
    assert s1["targets"]["confirmation"] is None and s1["excluded_confirmations"] == [0, 2]


def test_dose_match_within_five_percent():
    # most probable failure: the larger bank is trimmed past the window or not trimmed at all
    small = [{"id": f"o{i}", "target_tokens": 100} for i in range(10)]
    big = [{"id": f"t{i}", "target_tokens": 37 + i} for i in range(40)]
    r = V.dose_match({"ordinary": small, "tenet": big})
    assert r["subsampled"] == "tenet" and r["achievable"]
    assert 950 <= r["kept_tokens"] <= 1050
    same = V.dose_match({"ordinary": small, "tenet": small[:10]})
    assert same["subsampled"] is None and same["achievable"]
