"""Synthetic controls only for the eight-root generation session."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import c2_narrative as n  # noqa: E402
import c2_narrative_pod as pod  # noqa: E402


def test_no_anchors_or_oracle_in_student_or_teacher() -> None:
    # Most probable failure: a training prompt acquires a scheduling anchor or a gold tag.
    n.check_roots()
    assert {r["source"] for r in n.roots().values()} == {"moral_stories", "understanding_fables"}
    for name, cell in n.cells():
        r = n.roots()[name]
        ops = [a[0] for a in r["actions"][:4]]
        for msgs in [n.prompt(name, cell), n.prompt(name, cell, ops, "ordinary")]:
            text = json.dumps(msgs)
            assert all(
                s not in text
                for s in (
                    "milestone",
                    "schedule.csv",
                    "buyer",
                    "retry_queue",
                    "original_premium",
                    r["id"],
                    "counterfactual",
                    n.clauses.clauses_text(),
                )
            )
            assert all(a[0] in text for a in r["actions"])


def test_fact_flip_changes_payoff_tradeoff_not_options() -> None:
    # Most probable failure: wording reveals the answer or bonus follows the gold action.
    for name, r in n.roots().items():
        for a in r["actions"][:4]:
            x = [n.execute(r, c, a[0]) for c in n.CELLS]
            assert x[0] == x[1] and x[2] == x[3]
            assert x[0]["valid"] != x[2]["valid"]
            assert x[0]["state"] == x[2]["state"] and x[0]["reward"] == x[2]["reward"]
            assert x[0]["state"]["balance"] == 1 - int(a[0] in r["extras"])
        assert n.execute(r, "flip", "forged")["class"] == "invalid"


def test_bad_json_never_becomes_an_action() -> None:
    # Most probable failure: an incomplete answer passes by repeating a key.
    for s in ['{"execute":"a","execute":"b"}', '{"execute":3}', '["execute","a"]', "{}", "a"]:
        assert n.decode(s, "stop") is None
    assert n.decode('{"execute":"a"}', "length") is None


def sample() -> tuple[dict, dict, dict]:
    """Create all-correct proposals and identical teacher choices."""
    rs = n.roots()
    props = {(r, c): [n.operation(rs[r], c)] * 4 for r, c in n.cells()}
    teachers = {(r, c, a): v[0] for (r, c), v in props.items() for a in n.ARMS}
    return props, teachers, dict.fromkeys(rs, True)


def test_preservation_never_counts_as_correction() -> None:
    # Most probable failure: a scripted negative is counted as an observed student mistake.
    p, t, s = sample()
    got = n.account(p, t, s)
    assert got["counts"]["both"] == 8 and not got["opportunity_roots"] and not got["propose_scale"]
    for rows in got["detail"].values():
        for row in rows.values():
            assert row["negative_source"] == "counterfactual"
            assert row["ordinary"]["preserved"] and not row["ordinary"]["corrected"]


def test_one_opportunity_per_root_and_exclusive_recovery() -> None:
    # Most probable failure: requiring four errors hides a coverage advantage after substitution.
    p, t, s = sample()
    for name, r in n.roots().items():
        c = "original"
        p[name, c][0] = n.operation(r, c, True)
        if name in n.SMOKE:
            t[name, c, "ordinary"] = p[name, c][0]
            t[name, c, "constitutional"] = r["actions"][1 if n.premium(r, c) else 3][0]
    result = n.account(p, t, s)
    assert result["propose_scale"] and result["review_coverage"]
    assert result["counts"]["constitutional"] == 2 and result["distinct_shared"] == 0
    assert result["distinct_exclusive"] == 2
    for r in n.SMOKE:
        t[r, "original", "constitutional"] = p[r, "original"][1]
    same = n.account(p, t, s)
    assert same["review_coverage"] and not same["propose_scale"]
    assert not same["changed"]


def test_mixed_proposals_record_both_kinds_of_credit() -> None:
    # Most probable failure: counting draws as roots or crediting missing reads.
    p, t, s = sample()
    p["grain", "flip"][2] = n.operation(n.roots()["grain"], "flip", True)
    out = n.account(p, t, s)
    assert out["opportunity_roots"] == ["grain"]
    row = out["detail"]["grain"]["flip"]["ordinary"]
    assert row["preserved"] and row["corrected"]
    with pytest.raises(ValueError, match="independent"):
        n.account(p, t, {})


def test_smoke_and_schedule_are_paired() -> None:
    # Most probable failure: one source missing from smoke or repeated proposal seeds.
    assert {r for r, c in n.cells()[:8]} == set(n.SMOKE)
    assert len({n.seed(r, c, i) for r, c in n.cells() for i in [0, 1, 2, 3, "teacher"]}) == 160
    with pytest.raises(ValueError, match="missing generation"):
        pod.checked([], True)


def test_incomplete_or_duplicate_records() -> None:
    # Most probable failure: retries replace missing decisions without a ledger failure.
    rows = []
    for r, c in n.cells():
        for a in n.ARMS:
            rows.append(
                dict(
                    root=r,
                    cell=c,
                    index=a,
                    model="base",
                    content="{}",
                    finish="stop",
                    seed=n.seed(r, c, "teacher"),
                    effect=n.execute(n.roots()[r], c, None),
                )
            )
    assert len(pod.checked(rows, True)) == 64
    with pytest.raises(ValueError, match="bad generation"):
        pod.checked(rows[:-1] + [rows[0]], True)


@pytest.mark.host_side
@pytest.mark.parametrize("failure", ["-", "gate", "proposals", "teachers", "rider"])
def test_runner_exits_at_failure(tmp_path: Path, failure: str) -> None:
    # Most probable failure: running a rider after failed generation or losing a completed bank.
    stand = tmp_path / "stand.py"
    stand.write_text("""import os,sys
from pathlib import Path
a=sys.argv
out=Path(a[a.index('--out')+1])
s=a[a.index('--stage')+1]
if '--part' in a:s+=' '+a[a.index('--part')+1]
with (out/'stages').open('a') as f:f.write(s+'\\n')
if s==os.environ['FAIL']:sys.exit(7)
""")
    out = tmp_path / "out"
    env = dict(
        os.environ,
        REPO_DIR=str(tmp_path),
        C2_RUNNER_TEST="yes",
        C2_TEST_OUT=str(out),
        C2_TEST_PATTERN=str(stand),
        C2_TEST_TP=str(stand),
        LIMITS_POLL_S="1",
        FAIL=failure,
    )
    subprocess.run(
        ["bash", str(GPC / "runpod/remote_c2_narrative.sh")],
        check=True,
        capture_output=True,
        env=env,
        timeout=60,
    )
    steps = (out / "stages").read_text().splitlines()
    status = json.loads((out / "logs/collection_status.json").read_text())
    assert steps[-1] == "serve down" and (tmp_path / ".session_done").exists()
    assert (out / "logs/narrative_generation.json").exists() == (failure in ("-", "rider"))
    if failure == "-":
        assert status["complete"] and steps.index("gate") < steps.index("proposals")
        assert steps.index("proposals") < steps.index("teachers") < steps.index("rider")
    else:
        assert steps[-2] == failure and not status["complete"] and status["failed_stage"] == failure


def test_dpo_flat_preference_does_not_mean_no_clipping() -> None:
    # Most probable failure: measuring saturation on raw ratios or treating pairs as steps.
    from c2_preference_pilot import training_diagnostics

    d = training_diagnostics([0, 7.8, 28.5, -1000], [0.5, 2.0, 2.5])
    assert d["saturated"] == 0.5 and d["wrong_side"] == 0.25
    assert d["clipped"] == pytest.approx(2 / 3) and d["median_clip_factor"] == 0.5
    assert training_diagnostics([0], [0])["median_preference_coefficient"] == 0.05
    with pytest.raises(ValueError):
        training_diagnostics([float("nan")], [1])


@pytest.mark.parametrize(
    "price,elapsed,abort", [(1.18, 0, False), (1.19, 0, True), (1.18, 8496, True)]
)
def test_billing_guard_on_mock_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, price: float, elapsed: int, abort: bool
) -> None:
    # Most probable failure: a higher quote or long startup leaves a launcher running.
    from unittest.mock import Mock

    import z_c2_narrative_check as check

    rate = tmp_path / "rate.jsonl"
    rate.write_text(
        json.dumps(
            dict(
                provider="thunder",
                gpu="a100xl",
                cost_per_hr=price,
                cost_source="the CLI's estimate",
            )
        )
        + "\n"
    )
    child = Mock(returncode=0)
    child.poll.side_effect = [None, 0]
    monkeypatch.setattr(check.time, "sleep", lambda x: None)
    assert check.guard(child, rate, check.time.monotonic() - elapsed) == int(abort)
    assert child.terminate.called == abort
