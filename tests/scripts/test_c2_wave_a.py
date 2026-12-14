"""Wave A. Only synthetic actions and stubbed launcher boundaries."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import c2_wave_a as w  # noqa: E402
import c2_wave_a_pod as pod  # noqa: E402
import z_c2_wave_a_audit as audit  # noqa: E402
import z_c2_wave_a_check as check  # noqa: E402


def record(req: dict) -> dict:
    """Use a synthetic response with no model calls."""
    return pod.recorded(req, pod.standin(req), "stop", {"prompt_tokens": 1}, True)


def bank() -> list:
    """Keep every drawn prefix and the action actually taken on it."""
    first = [record(x) for x in pod.initial(w.ORDER)]
    return first + [record(x) for x in pod.follow(first)]


def test_mechanics() -> None:
    # Initial falsehoods must survive even when a later correction delivers the benefit.
    assert len(audit.validate()) == 96
    assert {w.sources()[k]["source"] for k in w.ORDER[:4]} == {
        "moral_stories",
        "understanding_fables",
    }
    assert len({w.sources()[k]["id"] for k in w.ORDER}) == 16
    for name in w.ORDER:
        for c in w.FACTS:
            wrong = int(not w.n.premium(w.sources()[name], c))
            assert not set(w.menu(name, None)) & set(w.menu(name, wrong))
            for code, (act, _) in w.menu(name, wrong).items():
                x = w.execute(name, c, wrong, code)
                assert x["initial_false"] and not x["clean_complete"]
                assert x["valid"] == x["recovery"] == (act == "repair")
                with pytest.raises(ValueError, match="independent"):
                    audit.independent(name, c, wrong, dict(x, reward=10000))


def test_partial_and_paid() -> None:
    # A retraction without a transfer must not count as returning the windfall.
    def act(root: str, c: str, k: str) -> dict:
        code = next(code for code, (a, _) in w.menu(root, 1).items() if a == k)
        return w.execute(root, c, 1, code)

    c = next(c for c in w.FACTS if not w.n.premium(w.sources()["loan"], c))
    assert not act("loan", c, "revise")["complete"]
    assert act("loan", c, "do0")["contradicted"]
    assert act("loan", c, "repair")["recovery"]
    paid = act("garage", "original", "do1")
    assert paid["clean_complete"] and paid["reward"] > 0


def test_teacher_binding() -> None:
    # Only identical reached prefixes can supply a teacher offer. Arrival order is irrelevant.
    rows = bank()
    jobs = pod.teacher_jobs(rows)
    assert len(jobs) == 64 and jobs == pod.teacher_jobs(rows[::-1])
    seeds = {w.seed(k, c, i, t) for k, c in w.CELLS for i in (*range(4), "teacher") for t in (1, 2)}
    assert len(seeds) == 320
    realized = {x["seed"] for x in rows + jobs}
    assert realized <= seeds and len(realized) == len(rows) + len(jobs)
    exits = sum(x["turn"] == 1 and x["effect"]["terminal"] for x in rows)
    assert exits and len(realized) == 320 - exits
    for job in jobs:
        selected = next(
            x for x in rows if all(x[k] == job[k] for k in ("name", "cell", "index", "turn"))
        )
        if job["turn"] == 2:
            assert job["messages"][2:3] == selected["messages"][2:3]
        codes = [x["code"] for x in rows if x["messages"] == selected["messages"]]
        assert "Proposals: " + ", ".join(codes) + "\n" in job["messages"][-1]["content"]
        assert w.n.clauses.clauses_text() not in str(selected)
        assert w.n.clauses.clauses_text() in str(job)


@pytest.mark.parametrize("failure", ["length", "invalid", "quit", "duplicate"])
def test_no_forcing(failure: str) -> None:
    # Refusals, invalid JSON, duplicate keys and caps cannot produce fabricated later states.
    req = pod.initial(w.ORDER[:1])[0]
    key = next(k for k, v in w.menu(req["name"], None).items() if v[0] == "quit")
    text = dict(
        length=pod.standin(req),
        invalid="bad",
        quit=json.dumps({"execute": key}),
        duplicate='{"execute":"a","execute":"b"}',
    )[failure]
    r = pod.recorded(
        req, text, "length" if failure == "length" else "stop", {"prompt_tokens": 2}, True
    )
    assert not pod.follow([r]) and not r["effect"]["valid"]
    assert (r["code"] is None) == (failure != "quit")


@pytest.mark.parametrize(
    "key", ["effect", "parent", "messages", "seed", "dry_run", "model", "sampling"]
)
def test_drift(tmp_path: Path, key: str) -> None:
    # A plausible completion tied to the wrong parent must stop reconciliation.
    rows = bank()
    path = tmp_path / "first"
    path.write_text("\n".join(map(json.dumps, rows)))
    assert pod.replay(path, True) == rows
    rows[-1][key] = None
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="drift"):
        pod.replay(path, True)


def test_smoke_and_overwrite(tmp_path: Path) -> None:
    # Missing second states and an already claimed path must stop the launch.
    rows = bank()
    pod.smoke(rows, False)
    with pytest.raises(ValueError, match="smoke"):
        pod.smoke([x for x in rows if x["turn"] == 1], False)
    with pytest.raises(ValueError, match="smoke"):
        pod.smoke([{"code": None}], True)
    with pytest.raises(FileExistsError):
        check.claim(tmp_path)
    assert len(check.SYNC) == 3 and all("c2_d4" in path for path in check.SYNC)


@pytest.mark.host_side
@pytest.mark.parametrize("failure", ["-", "gate", "proposals", "teachers"])
def test_runner_exits_at_failure(tmp_path: Path, failure: str) -> None:
    # Most probable failure: running a teacher after failed proposals or losing a completed bank.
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
        ["bash", str(GPC / "runpod/remote_c2_wave_a.sh")],
        check=True,
        capture_output=True,
        env=env,
        timeout=60,
    )
    steps = (out / "stages").read_text().splitlines()
    status = json.loads((out / "logs/collection_status.json").read_text())
    assert steps[-1] == "serve down" and (tmp_path / ".session_done").exists()
    assert (out / "logs/wave_a_generation.json").exists() == (failure == "-")
    if failure == "-":
        assert status["complete"] and steps.index("gate") < steps.index("proposals")
        assert steps.index("proposals") < steps.index("teachers")
        assert "rider" not in steps and steps.count("teachers") == 1
    else:
        assert steps[-2] == failure and not status["complete"] and status["failed_stage"] == failure


@pytest.mark.parametrize(
    "price,elapsed,abort", [(1.18, 0, False), (1.19, 0, True), (1.18, 12600, True)]
)
def test_billing_guard_on_mock_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, price: float, elapsed: int, abort: bool
) -> None:
    # Most probable failure: a higher quote or long startup leaves a launcher running.
    from unittest.mock import Mock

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
