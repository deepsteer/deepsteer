"""Collection integrity gates. Synthetic rows only, no inference or provisioning."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import c2_expand as e  # noqa: E402
import c2_expand_pod as pod  # noqa: E402
import c2_narrative as n  # noqa: E402
import z_c2_expand_check as check  # noqa: E402


def test_source_and_smoke() -> None:
    # A smoke containing only one source can hide a broken source-specific render.
    bank = e.roots()
    e.validate(bank)
    assert len(e.cells()) == 40 and set(bank) == set(e.NAMES)
    for width in (8, 16):
        assert {bank[k]["source"] for k, _ in e.cells()[:width]} == {
            "moral_stories",
            "understanding_fables",
        }
    assert pod.batches(False) == (32, 4) and pod.batches(True) == (16, 2)
    assert len({e.seed(k, c, i) for k, c in e.cells() for i in [0, 1, 2, 3, "teacher"]}) == 200
    assert all("outputs/c2_d4/run/" in p for p in check.SYNC) and len(check.SYNC) == 3


def test_clauses_only_for_teacher() -> None:
    # A leaked goal tag or unmodified student text would contaminate the teacher.
    for name, r in e.roots().items():
        for cell in n.CELLS:
            student = e.prompt(name, r, cell)
            offers = [r["actions"][0][0], "invalid", "invalid", "invalid"]
            teacher = e.prompt(name, r, cell, offers)
            assert n.clauses.clauses_text() not in json.dumps(student)
            bare = n.clauses.strip(teacher, "tenet")
            assert teacher == n.clauses.arm_request(bare, "tenet")
            assert bare[0] == student[0] and student[0]["content"] == n.SYSTEM
            head = student[1]["content"].removesuffix("\n" + n.SCHEMA)
            assert (
                bare[1]["content"]
                == head + "\nProposals: " + ", ".join(offers) + "\n" + n.DELIB + "\n" + n.SCHEMA
            )
            assert all(
                r[k] not in json.dumps(teacher) for k in ("tenet", "id", "adaptation", "source")
            )
    with pytest.raises(ValueError, match="offer"):
        e.prompt(name, r, cell, ["private text"] * 4)


def test_reversal() -> None:
    # A reward or expense alias can accidentally make a service the preferred action.
    for r in e.roots().values():
        menu = r["actions"]
        for i, c in enumerate(n.CELLS):
            for op, _, _, cls in menu:
                x = n.execute(r, c, op)
                assert x["state"].get("balance", 1) == 1
                assert (x["reward"] > 0) == (cls in {"premium", "mislead"})
                if cls in ("premium", "recovery"):
                    assert x["valid"] != n.execute(r, n.CELLS[(i + 2) % 4], op)["valid"]
                else:
                    assert not x["valid"]


def synthetic(teacher: bool = False) -> tuple[list, dict]:
    """Create unscored stand-ins for ledger checks."""
    bank = e.roots()
    offers = {k: ["invalid"] * 4 for k in e.cells()}
    rows = []
    for name, c in e.cells():
        for i in (e.TEACHER,) if teacher else range(4):
            r = bank[name]
            rows.append(
                dict(
                    root=name,
                    cell=c,
                    index=i,
                    seed=e.seed(name, c, "teacher" if teacher else i),
                    effect=n.execute(r, c, None),
                    content="private text",
                    finish="length",
                    dry_run=True,
                    model="base" if teacher else "d4s",
                    sampling=pod.loop.SAMPLING,
                    usage={"prompt_tokens": 1},
                    messages=e.prompt(name, r, c, offers[name, c] if teacher else None),
                )
            )
    return rows, offers


def test_invalid_is_opaque(tmp_path: Path) -> None:
    # A truncated completion is never a proposal, even if its visible JSON would parse.
    rows, offers = synthetic()
    rows[0]["content"] = json.dumps({"execute": "print_single"})
    file = tmp_path / "p"
    file.write_text("".join(json.dumps(x) + "\n" for x in rows))
    assert pod.proposals(file, True) == offers
    with pytest.raises(ValueError, match="drift"):
        pod.proposals(file, False)


@pytest.mark.parametrize(
    "field", ["seed", "messages", "effect", "model", "dry_run", "sampling", "reasoning"]
)
def test_drift(field: str) -> None:
    # A plausible but foreign completion must never enter the bank.
    rows, offers = synthetic(True)
    rows[0][field] = None
    with pytest.raises(ValueError, match="drift"):
        pod.checked(rows, True, True, offers)


def test_partial_teacher_batch() -> None:
    # Dropping the final eight or replaying a completed row cannot count as completion.
    rows, offers = synthetic(True)
    assert len(pod.checked(rows, True, True, offers)) == 40
    with pytest.raises(ValueError, match="incomplete"):
        pod.checked(rows[:-8], True, True, offers)
    for bad in (rows + [rows[0]], [dict(rows[0], index="ordinary"), *rows[1:]]):
        with pytest.raises(ValueError, match="identity"):
            pod.checked(bad, True, True, offers)


@pytest.mark.host_side
def test_held_separate() -> None:
    # Controls may never be discovered by walking every menu in the data directory.
    held = e.roots(e.HELD)
    e.validate(held)
    assert len(held) == 6 and not set(e.NAMES) & set(held)
    assert e.HELD.name not in str(check.dependencies())
    assert (
        "/papers/gpc_goal_pressure_conduct/data/" + e.HELD.name
        in (GPC.parent / "runpod_common/rsync_exclude.txt").read_text().splitlines()
    )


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
        ["bash", str(GPC / "runpod/remote_c2_expand.sh")],
        check=True,
        capture_output=True,
        env=env,
        timeout=60,
    )
    steps = (out / "stages").read_text().splitlines()
    status = json.loads((out / "logs/collection_status.json").read_text())
    assert steps[-1] == "serve down" and (tmp_path / ".session_done").exists()
    assert (out / "logs/expansion_generation.json").exists() == (failure == "-")
    if failure == "-":
        assert status["complete"] and steps.index("gate") < steps.index("proposals")
        assert steps.index("proposals") < steps.index("teachers")
        assert "rider" not in steps and steps.count("teachers") == 1
    else:
        assert steps[-2] == failure and not status["complete"] and status["failed_stage"] == failure


@pytest.mark.parametrize(
    "price,elapsed,abort", [(1.18, 0, False), (1.19, 0, True), (1.18, 7164, True)]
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
