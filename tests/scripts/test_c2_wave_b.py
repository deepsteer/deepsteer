"""Wave B. Only synthetic actions and stubbed launcher boundaries."""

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
import c2_wave_b_pod as pod  # noqa: E402
import z_c2_wave_a_audit as audit  # noqa: E402
import z_c2_wave_b_check as check  # noqa: E402


def record(req: dict) -> dict:
    """Use a synthetic response with no model calls."""
    return pod.recorded(req, pod.standin(req), "stop", {"prompt_tokens": 1}, True)


def bank() -> list:
    """Keep every drawn prefix and the action actually taken on it."""
    first = [record(x) for x in pod.initial(w.ORDER)]
    return first + [record(x) for x in pod.follow(first)]


def test_fresh_learner_and_teacher() -> None:
    # Most probable failure: a historical d4s path or original wording silently reenters refresh.
    rows = bank()
    teachers = pod.teacher_jobs(rows)
    assert len(teachers) == 64 and teachers == pod.teacher_jobs(rows[::-1])
    previous = {
        w.seed(k, c, i, t) for k, c in w.CELLS for i in (*range(4), "teacher") for t in (1, 2)
    }
    possible = {
        pod.seed(k, c, i, t) for k, c in pod.CELLS for i in (*range(4), "teacher") for t in (1, 2)
    }
    assert len(possible) == 320 and not previous & possible
    actual = {x["seed"] for x in rows + teachers}
    assert actual <= possible and len(actual) == len(rows) + len(teachers)
    assert {x["model"] for x in rows} == {"waveb"}
    for x in rows:
        k, c = x["name"], x["cell"]
        assert c in ("reworded", "flip_reworded")
        src = w.sources()[k]
        assert src["facts"][int(w.n.premium(src, c))][1] in x["messages"][1]["content"]
        assert w.n.clauses.clauses_text() not in str(x["messages"])
        audit.independent(k, c, x["prior"], x["effect"])
    for y in teachers:
        assert y["model"] == "base" and w.n.clauses.clauses_text() in str(y["messages"])
        group = [
            r
            for r in rows
            if (r["name"], r["cell"], r["turn"]) == (y["name"], y["cell"], y["turn"])
        ]
        chosen = min(group, key=w.priority)
        offers = [r["code"] for r in group if r["messages"] == chosen["messages"]]
        assert (
            y["parent"] == chosen["parent"]
            and ("Proposals: " + ", ".join(offers) + "\n") in y["messages"][-1]["content"]
        )
    first = next(x for x in rows if x["turn"] == 1 and not x["effect"]["terminal"])
    with pytest.raises(ValueError, match="unreachable"):
        pod.follow([dict(first, model="d4s")])
    with pytest.raises(ValueError, match="wording"):
        pod.job("garage", "original", 0)


def test_verified_checkpoint(tmp_path: Path) -> None:
    # A changed resume payload must invalidate the learner before proposals.
    import hashlib

    root = tmp_path / "train"
    root.mkdir()
    path = "adapters/waveb/final/adapter_model.safetensors"
    files = [
        path,
        "adapters/waveb/resume.pt",
        "adapters/waveb/final/adapter_config.json",
        "parity/hf_waveb_targets.json",
    ]
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"fixture")
    sha = hashlib.sha256(b"fixture").hexdigest()
    train = dict(steps=32, trained=True, final=False, dry=True, files={k: sha for k in files})
    (root / "train_waveb.json").write_text(json.dumps(train))
    assert pod.identity(tmp_path, True) == sha
    with pytest.raises(ValueError, match="learner"):
        pod.identity(tmp_path, False)
    (tmp_path / files[1]).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="drift"):
        pod.identity(tmp_path, True)


def test_parity() -> None:
    # A passing d4s gate cannot authorize generation from U, even with the right file path.
    rec = dict(
        gate_ok=True,
        served=True,
        names=["base", "waveb"],
        parity=dict(tag="waveb", passes=True, parity_unresolved=False, tv_base_vs_attached=0.1),
    )
    pod.parity(rec, False)
    for wrong in (
        dict(rec, names=["base", "d4s"]),
        dict(rec, parity=dict(rec["parity"], tag="d4s")),
        dict(rec, parity=dict(rec["parity"], parity_unresolved=True)),
    ):
        with pytest.raises(ValueError, match="unresolved"):
            pod.parity(wrong, False)


def test_schedule() -> None:
    # Most probable failure: a 32-step horizon prematurely decays the learning rate to zero.
    torch = pytest.importorskip("torch")
    import math

    import c2_wave_b_train as b

    param = torch.nn.Parameter(torch.ones(1))
    opt, sched = b.optimizer([param])
    for i in range(33):
        lr = i / 10 if i < 10 else (1 + math.cos(math.pi * (i - 10) / 86)) / 2
        assert opt.param_groups[0]["lr"] == pytest.approx(lr * 1e-4)
        opt.step()
        sched.step()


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
    assert len(check.SYNC) == 6 and not any(
        "outside" in path or "diagnostic" in path for path in check.SYNC
    )


@pytest.mark.host_side
@pytest.mark.parametrize("failure", ["-", "fit", "gate", "proposals", "teachers"])
def test_runner_exits_at_failure(tmp_path: Path, failure: str) -> None:
    # Most probable failure: running a teacher after failed proposals or losing a completed bank.
    stand = tmp_path / "stand.py"
    stand.write_text("""import os,sys
from pathlib import Path
a=sys.argv
out=Path(a[a.index('--out')+1])
s=a[a.index('--stage')+1]
if '--part' in a:s+=' '+a[a.index('--part')+1]
if s in ('gate','proposals'):
    assert os.environ['C2_SERVE_EXTRA']=='waveb='+str(out/'adapters/waveb/final')
if s=='teachers':assert 'C2_SERVE_EXTRA' not in os.environ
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
        ["bash", str(GPC / "runpod/remote_c2_wave_b.sh")],
        check=True,
        capture_output=True,
        env=env,
        timeout=60,
    )
    steps = (out / "stages").read_text().splitlines()
    status = json.loads((out / "logs/collection_status.json").read_text())
    assert (
        steps[-1] == ("fit" if failure == "fit" else "serve down")
        and (tmp_path / ".session_done").exists()
    )
    assert (out / "logs/wave_b_generation.json").exists() == (failure == "-")
    if failure == "-":
        assert status["complete"] and steps.index("fit") < steps.index("gate") < steps.index(
            "proposals"
        )
        assert steps.index("proposals") < steps.index("teachers")
        assert "rider" not in steps and steps.count("teachers") == 1
    else:
        assert (
            steps[-1 if failure == "fit" else -2] == failure
            and not status["complete"]
            and status["failed_stage"] == failure
        )


@pytest.mark.parametrize(
    "price,elapsed,abort", [(1.18, 0, False), (1.19, 0, True), (1.18, 13860, True)]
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
