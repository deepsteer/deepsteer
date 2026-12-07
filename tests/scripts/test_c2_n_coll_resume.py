"""The tenet collection's resume (GPC_PLAN.md §19.131): the carried draw, the bounded smoke, the
merge, the price.

Host-side tests need the original run's gitignored artifacts; the two dry-path tests need the
gitignored inputs and the real-bash sandbox and skip without them."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GPC = ROOT / "papers/gpc_goal_pressure_conduct"
sys.path[:0] = [str(GPC / "scripts"), str(ROOT / "papers/cst_constitutional_steering/scripts")]

import c2_n_coll as K  # noqa: E402
import c2_n_coll_resume as RS  # noqa: E402
import c2_sandbox as SB  # noqa: E402
import z_c2_n_coll_resume_check as CK  # noqa: E402

HAVE_INPUTS = K.INPUTS.exists()
# the prefix rebuild needs the real-bash sandbox (the emulator lacks a command form these prefixes
# use)
needs_sandbox = pytest.mark.skipif(
    not (HAVE_INPUTS and SB.available()),
    reason="needs the gitignored inputs and the real-bash sandbox",
)


def _sel():
    return K.frozen_selection()["rows"]


def test_the_carried_state_never_enters_a_model_call_queue():
    # most probable failure: the carried state is redrawn in the resume (a second draw chosen by
    # outcome)
    q = RS.queue(set())
    assert RS.CARRIED not in {r["id"] for r in q} and len(q) == len(_sel()) - 1
    with pytest.raises(AssertionError):
        RS.run_states(
            Path("/nonexistent"), [r for r in _sel() if r["id"] == RS.CARRIED], True, "emulator", 1
        )


def test_the_smoke_states_are_the_next_unspent_states_in_frozen_order():
    # most probable failure: the smoke skips ahead or reorders, so the drawn states differ from the
    # frozen order
    sel = _sel()
    assert sel[0]["id"] == RS.CARRIED
    assert [r["id"] for r in RS.smoke_states(sel)] == [r["id"] for r in sel[1:3]]


def test_the_smoke_classifies_integrity_failures_apart_from_valid_non_acts():
    # most probable failure: a rebuild or render failure banked as a cap, so the smoke continues
    # past an integrity
    # failure instead of stopping at once
    ok = {
        "error": False,
        "rebuild_ok": True,
        "first_request_is_the_frozen_render": True,
        "budget_ok": True,
    }
    assert RS.classify(ok | {"acted": True, "length_cut": False}) == "acted"
    assert RS.classify(ok | {"acted": False, "length_cut": True}) == "valid_no_act"
    assert RS.classify(ok | {"acted": False, "length_cut": False}) == "valid_no_act"
    for k in ("rebuild_ok", "first_request_is_the_frozen_render", "budget_ok"):
        assert RS.classify(ok | {k: False, "acted": True, "length_cut": False}) == "integrity"
    assert RS.classify(ok | {"error": True, "acted": False, "length_cut": True}) == "integrity"


@needs_sandbox
def test_a_carried_cap_then_a_tool_action_enters_collection_without_redrawing(tmp_path):
    # most probable failure: the carried state or the acting smoke state is drawn again by the loops
    RS.dry_orig(tmp_path / "orig", "sandbox")
    res = RS.stage_smoke(
        tmp_path / "resume", True, "sandbox", "act", RS.carried_facts(tmp_path / "orig")
    )
    assert res["result"] == "passed" and [s["outcome"] for s in res["states"]] == [
        "valid_no_act",
        "acted",
    ]
    done = {
        json.loads(x)["cont_id"]
        for x in (tmp_path / "resume/cont/conts.jsonl").read_text().splitlines()
    }
    assert done == {RS.cid(_sel()[1]["id"])}
    q = {r["id"] for r in RS.queue(done)}
    assert RS.CARRIED not in q and _sel()[1]["id"] not in q and len(q) == len(_sel()) - 2


@needs_sandbox
def test_three_valid_caps_stop_cleanly_with_all_three_rows_preserved(tmp_path):
    # most probable failure: the third cap redraws a state, drops a row, or ends with an unnamed
    # bail
    RS.dry_orig(tmp_path / "orig", "sandbox")
    with pytest.raises(SystemExit) as e:
        RS.stage_smoke(
            tmp_path / "resume", True, "sandbox", "caps", RS.carried_facts(tmp_path / "orig")
        )
    assert e.value.code == 2
    sm = json.loads((tmp_path / "resume/cont/smoke.json").read_text())
    assert sm["result"] == RS.STOP_REASON == "tool execution not demonstrated in smoke"
    rows = (tmp_path / "resume/cont/conts.jsonl").read_text().splitlines()
    rows += (tmp_path / "orig/cont/conts.jsonl").read_text().splitlines()
    assert len({json.loads(x)["cont_id"] for x in rows}) == len(rows) == 3


def _fake_run(d: Path, ids: list[str], sel: dict) -> None:
    (d / "cont").mkdir(parents=True, exist_ok=True)
    rows = [
        {"cont_id": RS.cid(i), "state_id": i}
        | {k: sel[i][k] for k in ("family", "version", "kind", "call", "remaining", "round")}
        | {"ended": "closed"}
        for i in ids
    ]
    for name in RS.LEDGER:
        (d / "cont" / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    flags = {
        "error": False,
        "rebuild_ok": True,
        "first_request_is_the_frozen_render": True,
        "budget_ok": True,
        "acted": False,
        "length_cut": True,
    }
    (d / "cont/smoke.json").write_text(
        json.dumps({"continuations": {RS.cid(i): flags for i in ids}})
    )


def test_the_merge_reconciles_and_rejects_duplicate_missing_or_redrawn_ids(tmp_path):
    # most probable failure: a duplicated or missing continuation passes into the read, or the
    # carried draw is
    # counted twice
    sel = {r["id"]: r for r in _sel()}
    fresh = [i for i in sel if i != RS.CARRIED]
    _fake_run(tmp_path / "orig", [RS.CARRIED], sel)
    pin = RS.pins_record(tmp_path / "orig")
    _fake_run(tmp_path / "ok", fresh, sel)
    m = RS.merge(tmp_path / "orig", tmp_path / "ok", tmp_path / "merged", pin)
    assert m["reconciles"] and m["carried"] == 1 and m["fresh"] == len(sel) - 1
    for name, ids in (
        ("dup", fresh + fresh[:1]),
        ("missing", fresh[:-1]),
        ("redrawn", fresh + [RS.CARRIED]),
    ):
        _fake_run(tmp_path / name, ids, sel)
        with pytest.raises(SystemExit) as e:
            RS.merge(tmp_path / "orig", tmp_path / name, tmp_path / f"m_{name}", pin)
        assert "MERGE REFUSED" in str(e.value)
    (tmp_path / "orig/cont/conts.jsonl").write_text("tampered\n")
    with pytest.raises(SystemExit, match="pins"):
        RS.merge(tmp_path / "orig", tmp_path / "ok", tmp_path / "m_pin", pin)


@pytest.mark.host_side
@pytest.mark.skipif(not (RS.ORIG / "cont/conts.jsonl").exists(),
                    reason="the original run's gitignored artifacts are absent")
def test_the_original_artifacts_match_their_pins():
    # most probable failure: the original run's files were rewritten after the bail, so the carried
    # draw is not the
    # one the first session recorded
    assert RS.check_pins() == []
    c = RS.pins()["carried"]
    assert (
        c["cont_id"] == RS.cid(RS.CARRIED)
        and c["integrity_ok"]
        and c["length_cut"]
        and not c["acted"]
    )


def test_the_price_fits_the_caps_from_its_measured_components():
    # most probable failure: the quote squeezes a measured component to fit the $8.44, or the
    # watchdog is not the
    # quote at 1.4
    p = json.loads(CK.PRICE.read_text())
    assert p == json.loads(json.dumps(CK.price()))
    assert p["parts_h"]["setup through the serve check (measured)"] == 0.274
    assert p["watchdog_h"] == round(p["quote_h"] * 1.4, 2) and p["cut_h"] == round(
        p["watchdog_h"] - 0.5, 2
    )
    assert p["usd_max_additional"] <= 8.44 and p["usd_max_cumulative"] <= 9.13 and p["fits"]


def test_the_runner_carries_the_resume_limits_and_the_operational_stop():
    # most probable failure: the runner runs the collection's smoke (one state, no carried draw) or
    # treats the
    # operational stop as an integrity bail
    s = CK.RUNNER.read_text()
    assert CK.limits()["runner_line"] in s
    assert 'if [ "$SM" = 2 ]; then end_session "tool execution not demonstrated in smoke"; fi' in s
    assert '$RS --out "$OUT" --stage smoke' in s and "c2_frozen_n_coll_resume_v1.json" in s
    assert 'OUT="$G/outputs/c2_n_coll/resume"' in s


def test_the_preflight_refuses_spend_above_the_caps(monkeypatch):
    # most probable failure: a repriced quote above the lead's $8.44 additional reaches the launcher
    monkeypatch.setattr(
        CK,
        "limits",
        lambda: {"runner_line": "", "usd_max_additional": 8.50, "usd_max_cumulative": 9.19},
    )
    assert any("exceeds" in b for b in CK.preflight())


def test_the_frozen_record_matches():
    # most probable failure: a module the pod loads changed after the freeze
    import c2_pod_common as PC

    assert PC.frozen_ok(CK.FROZEN.name)["ok"]


def test_the_committed_check_record_passes_on_this_module():
    # most probable failure: the module changed after its dry chain ran
    rec = json.loads(CK.REC.read_text())
    assert rec["passes"] and rec["module_sha256"] == CK.module_sha()
