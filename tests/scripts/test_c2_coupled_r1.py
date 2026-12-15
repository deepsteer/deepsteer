"""A83. Check the actual transfer filters, immutable comparison and replacement claim."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import z_c2_coupled_r1 as check  # noqa: E402


def test_actual_filters(tmp_path: Path) -> None:
    # Dropping the subtree loses importable code. Restoring the whole tree leaks data.
    if not shutil.which("rsync"):
        pytest.skip("requires the launcher rsync binary")
    src = tmp_path / "src"
    pkg = src / check.CORPORA
    pkg.mkdir(parents=True)
    for name in check.SOURCES:
        shutil.copyfile(GPC.parents[1] / check.CORPORA / name, pkg / name)
    (pkg / "extra.py").touch()
    (pkg / "examples.jsonl").touch()
    (pkg / "nested").mkdir()
    (pkg / "nested/data.txt").touch()
    for version, rule in [("broken", "runpod/c2_coupled_exclude.txt"), ("fixed", check.FILTER)]:
        subprocess.run(
            [
                "rsync",
                "-a",
                "--exclude-from",
                str(GPC / rule),
                str(src) + "/",
                str(tmp_path / version) + "/",
            ],
            check=True,
        )
    with pytest.raises(FileNotFoundError):
        check.verify_sources(tmp_path / "broken")
    fixed = tmp_path / "fixed"
    check.verify_sources(fixed)
    for name in check.SOURCES:
        assert (fixed / check.CORPORA / name).read_bytes() == (pkg / name).read_bytes()
    (fixed / check.CORPORA / "data").touch()
    with pytest.raises(ValueError, match="package inventory"):
        check.verify_sources(fixed)


def test_freeze_and_session_scope() -> None:
    # An operational repair must not replace a single scientific input, limit or stage.
    check.scope()
    original = check.original
    assert original.RUN != check.RUN and original.FROZEN != check.FROZEN
    assert check.sha(original.FROZEN) == check.PARENT
    base = json.loads(original.FROZEN.read_text())
    revised = json.loads(check.FROZEN.read_text())
    for key in (
        "registration",
        "updates",
        "limits",
        "maximum",
        "expected",
        "paths",
        "policies",
        "sync_bytes",
        "prompts_per_policy",
    ):
        assert revised[key] == base[key]
    assert revised["parent"] == check.PARENT
    assert revised["results"] == "outputs/c2_coupled/run_r1"
    assert base["sha256"].items() <= revised["sha256"].items()
    assert set(revised["sha256"]) == set(base["sha256"]) | set(check.EXTRA)
    for name in check.EXTRA:
        assert check.sha(GPC / name) == revised["sha256"][name]


def test_rehearsal_and_reuse(tmp_path: Path) -> None:
    # A passing preflight for another snapshot or a previously claimed run must stop.
    dest = tmp_path / "run_r1"
    proof = tmp_path / "receipt.json"
    with pytest.raises(SystemExit, match="missing or stale"):
        check.ready(dest, proof, "new")
    good = dict(
        freeze="new",
        broken="deepsteer.datasets.corpora",
        isolated=True,
        updates=64,
        replay={"S": 4800, "BI": 4608},
    )
    for drift in (
        dict(freeze="old"),
        dict(isolated=False),
        dict(updates=0),
        dict(broken=None),
        dict(replay={"S": 4800}),
    ):
        proof.write_text(json.dumps(good | drift))
        with pytest.raises(SystemExit, match="missing or stale"):
            check.ready(dest, proof, "new")
    proof.write_text(json.dumps(good))
    check.ready(dest, proof, "new")
    dest.mkdir()
    with pytest.raises(SystemExit, match="output directory exists"):
        check.ready(dest, proof, "new")


def test_partial_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A matching digest of a list alone says nothing about later partial-file edits.
    audit = tmp_path / "ramv3vec_audit"
    audit.mkdir()
    run = tmp_path / "run"
    run.mkdir()
    entries = []
    for i in range(13):
        path = run / str(i)
        path.write_text(str(i))
        entries.append(f"{check.sha(path)}  run/{i}\n")
    for name in ("partial", "evidence"):
        manifest = audit / (name + ".sha256")
        manifest.write_text("".join(entries))
        monkeypatch.setattr(check, name.upper(), check.sha(manifest))
    check.archive(tmp_path)
    (run / "0").write_text("changed")
    with pytest.raises(ValueError, match="original artifact"):
        check.archive(tmp_path)
