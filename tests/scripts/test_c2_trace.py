"""§19.334. Freeze equivalence, actual child catches and opaque fallback."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import FunctionType, TracebackType
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

import pytest

from tests.scripts import test_c2_prefix as prior

GPC = prior.GPC
S = GPC / "scripts"
sys.path.insert(0, str(S))
import c2_prefix_copy as pc  # noqa: E402
import c2_prefix_pod as old  # noqa: E402
import c2_trace_faults as faults  # noqa: E402
import c2_trace_pod as pod  # noqa: E402
import c2_trace_sites as sites  # noqa: E402
import z_c2_trace_check as check  # noqa: E402
import z_c2_trace_dry as dry  # noqa: E402


@pytest.mark.host_side
@pytest.mark.parametrize(
    "fail", ["once", "always", "price", "listed", "interpreter", "partial", "corrupt"]
)
def test_unattended(tmp_path: Path, fail: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Exercise the unchanged provider sandbox with the successor's real remote command.
    def run(*args: Any, **kwargs: Any) -> Any:
        env = kwargs["env"]
        assert env["REMOTE_SCRIPT"].endswith("/remote_c2_prefix.sh")
        env["REMOTE_SCRIPT"] = "papers/gpc_goal_pressure_conduct/" + check.RUNNER
        return subprocess.run(*args, **kwargs)

    monkeypatch.setattr(prior, "subprocess", NS(run=run))
    prior.test_unattended(tmp_path, fail)


def test_destinations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The new child must neither consume stale weights nor share a run or seal.
    assert check.RUN == GPC / "outputs/c2_public/run_r5"
    assert check.SERVED_DIR == check.RUN.with_name("run_r5_served")
    assert check.FROZEN == GPC / "data/c2_frozen_trace_v1.json"
    assert check.price() == check.parent.price() and check.price()["maximum"] == 2.54
    monkeypatch.setattr(prior, "check", check)
    prior.test_stale_before_claim(tmp_path, monkeypatch)
    check.SERVED_DIR.unlink()
    check.RUN.mkdir()
    with pytest.raises(SystemExit, match="output directory exists"):
        check.main()


def test_success_equivalence() -> None:
    # No new operation, payload, assertion or ordering change on any successful residency.
    import c2_prefix_audit as old_audit
    import c2_prefix_worker as worker
    import c2_trace_audit as new_audit
    import c2_trace_worker as new

    assert inspect.getsource(worker.run) == inspect.getsource(new.run)
    assert inspect.getsource(old_audit.main) == inspect.getsource(new_audit.main)
    assert new_audit.reconcile is old_audit.reconcile
    assert new.RUN == pod.RUN == check.RUN
    assert new.SERVED_DIR == pod.SERVED_DIR == check.SERVED_DIR
    for symbol in ("boot", "binding", "backend", "serve", "staged", "dispatch", "c", "require"):
        assert getattr(new, symbol) is getattr(worker, symbol)

    def success(mod: Any) -> str:
        text = (
            inspect.getsource(mod)
            .replace("19.332", "19.334")
            .replace("z_c2_prefix_check", "z_c2_trace_check")
            .replace("import c2_prefix_worker", "import c2_trace_worker")
            .replace("Journal, plan, receipt", "Journal, plan")
        )
        tree = ast.parse(text)
        (child,) = (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "child")
        (body,) = (n for n in child.body if isinstance(n, ast.Try))
        (handler,) = body.handlers
        assert ast.unparse(handler.body[-1]) == "raise SystemExit(1) from None"
        handler.body = handler.body[-1:]
        return ast.dump(tree)

    assert success(pod) == success(old)
    for src in ("launch_c2_prefix.sh", "remote_c2_prefix.sh"):
        path = GPC / "runpod" / src
        changed = path.read_text().replace("19.332", "19.334").replace("c2_prefix", "c2_trace")
        changed = changed.replace("c2-prefix", "c2-trace").replace("run_r4", "run_r5")
        assert (
            changed.replace("test_c2_trace.py", "test_c2_prefix.py")
            == path.with_name(src.replace("prefix", "trace")).read_text()
        )


def test_site_pins() -> None:
    # A shifted index or a missing digest must never name a nearby assertion.
    pins = faults._project()
    assert set(pins) == set(sites.SITES)
    assert {k for k, _ in sites.BOUNDARIES} <= pins.keys() | sites.WHEEL.keys()
    labels = []
    for name, table in sites.SITES.items():
        source = (S / (name + ".py")).read_bytes()
        assert hashlib.sha256(source).hexdigest() == pins[name]
        calls = [
            n.lineno
            for n in ast.walk(ast.parse(source))
            if isinstance(n, ast.Call) and ast.unparse(n.func) == "require"
        ]
        assert all(calls.count(line) == 1 for line in table)
        labels.extend(table.values())
    assert len(labels) == len(set(labels))


def test_actual_catches(tmp_path: Path) -> None:
    # A106 fails before and separates afterward on the exact same synthetic inputs.
    table = dry.cases()
    for label, (phase, boundary, fail) in table.items():
        if label not in ("raw_call", "sampling_order", "readback_coverage"):
            historical = dry.inject(tmp_path / ("old_" + label), phase, fail, old)
            assert historical == {
                "phase": phase,
                "status": "failed",
                "faults": [{"class": "value", "frames": []}],
            }
        assert dry.inject(tmp_path / label, phase, fail) == {
            "phase": phase,
            "status": "failed",
            "faults": [{"class": "value", "frames": [boundary], "check": label}],
        }


def test_opaque(tmp_path: Path) -> None:
    # Unknown exceptions may contain private text, trigger code or impersonate known messages.
    seen = []

    class Hostile(ValueError):
        def __getattribute__(self, key: str) -> Any:
            seen.append(key)
            raise AssertionError

        def __str__(self) -> str:
            seen.append("string")
            raise AssertionError

        __repr__ = __str__

    def hostile() -> None:
        raise Hostile("SECRET/private/file.py:42", {"tokens": [90291]})

    def explicit() -> None:
        try:
            pc.mapped([])
        except ValueError as exc:
            raise RuntimeError("SECRET") from exc

    def implicit() -> None:
        try:
            pc.mapped([])
        except ValueError:
            raise ValueError("trainer keys")

    unknown = {"class": "other", "frames": [], "check": "unknown"}
    for fn, expected in (
        (hostile, [unknown]),
        (
            explicit,
            [
                unknown | {"class": "runtime"},
                {"class": "value", "frames": ["rename"], "check": "trainer_namespace"},
            ],
        ),
        (implicit, [unknown | {"class": "value"}]),
    ):
        rec = dry.inject(tmp_path / fn.__name__, "bind", fn)
        assert rec == {"phase": "bind", "status": "failed", "faults": expected}
        assert "SECRET" not in json.dumps(rec)
    assert not seen
    err = ValueError("SECRET")
    err.__cause__ = err
    assert faults.receipt("SECRET", err) == {
        "phase": "unknown",
        "status": "failed",
        "faults": [unknown | {"class": "value"}] * 3,
    }


@pytest.mark.parametrize("fault", ["globals", "clone", "replacement", "filename", "source", "line"])
def test_forged_site(tmp_path: Path, fault: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Filename, module name and a copied function body alone do not establish a trusted site.
    code = pc.mapped.__code__
    invoke = pc.mapped
    if fault == "globals":
        invoke = FunctionType(code, vars(pc).copy())
    elif fault == "clone":
        invoke = FunctionType(code.replace(), vars(pc))
    elif fault == "replacement":
        invoke = FunctionType(
            code.replace(
                co_consts=tuple(
                    "SECRET" if item == "trainer keys" else item for item in code.co_consts
                )
            ),
            vars(pc),
        )
        monkeypatch.setattr(pc, "mapped", invoke)
    elif fault == "filename":
        monkeypatch.setattr(pc, "__file__", str(tmp_path / "fake.py"))
    elif fault == "source":
        monkeypatch.setattr(faults, "PARENT", "0" * 64)

    def spoof() -> None:
        try:
            invoke([])
        except ValueError as exc:
            if fault == "line":
                tb = exc.__traceback__.tb_next
                exc.__traceback__ = TracebackType(tb.tb_next, tb.tb_frame, tb.tb_lasti, 43)
            raise exc

    rec = dry.inject(tmp_path / "fault", "bind", spoof)
    expected = ["rename"] if fault == "line" else []
    assert rec["faults"] == [{"class": "value", "frames": expected, "check": "unknown"}]


@pytest.mark.parametrize("fault", ["diagnostic", "write"])
def test_secondary_failure(tmp_path: Path, fault: str) -> None:
    # A secondary exception must not obscure a stop or allow the next phase to start.
    target, attribute = (faults, "receipt") if fault == "diagnostic" else (pod, "write")
    with patch.object(target, attribute, side_effect=MemoryError("SECRET")):
        rec = dry.inject(tmp_path / "failure", "bind", lambda: pc.mapped([]))
    assert rec == (
        {"phase": "unknown", "status": "failed", "faults": []} if fault == "diagnostic" else None
    )
