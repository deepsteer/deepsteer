"""§19.337. Deliberate failures on the production layout driver and frozen hooks."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

import pytest
import torch

from tests.scripts import test_c2_trace as trace

sys.path.insert(0, str(trace.S))
import c2_layout_driver as live  # noqa: E402
import c2_layout_faults as faults  # noqa: E402
import c2_layout_free as free  # noqa: E402
import c2_layout_panels as panels  # noqa: E402
import c2_layout_sites as sites  # noqa: E402
import c2_public_core as c  # noqa: E402
import z_c2_layout_check as check  # noqa: E402
import z_c2_layout_dry as dry  # noqa: E402


@pytest.mark.host_side
@pytest.mark.parametrize(
    "fail", ["once", "always", "price", "listed", "interpreter", "partial", "corrupt"]
)
def test_unattended(tmp_path: Path, fail: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # The provider fixture must capture the actual successor command.
    monkeypatch.setattr(trace, "check", check)
    trace.test_unattended(tmp_path, fail, monkeypatch)


def test_destinations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A stale staging directory or previous bank must stop before provisioning.
    assert check.RUN == trace.GPC / "outputs/c2_public/run_r6"
    assert check.SERVED_DIR == check.RUN.with_name("run_r6_served")
    assert check.FROZEN == trace.GPC / "data/c2_frozen_layout_v1.json"
    assert check.price()["maximum"] == 2.54 and check.price()["expected"] == 1.22
    monkeypatch.setattr(trace.prior, "check", check)
    trace.prior.test_stale_before_claim(tmp_path, monkeypatch)
    check.SERVED_DIR.unlink()
    check.RUN.mkdir()
    with pytest.raises(SystemExit, match="output directory exists"):
        check.main()


def test_failure_receipts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A106. Preserve trusted labels, never classify an unknown by its error message.
    monkeypatch.setattr(trace, "sites", sites)
    monkeypatch.setattr(trace, "faults", faults)
    trace.test_site_pins()

    def run(*args: Any) -> None:
        sys.modules["c2_trace_worker"].run(*args)

    def cache() -> None:
        live.ownership(NS(block_tables=[]), (0,), {})

    def fake() -> None:
        raise ValueError("cache_groups secret")

    monkeypatch.setitem(sys.modules, "c2_layout_worker", NS(run=run))
    for fail, label, frames in (
        (cache, "driver_cache_groups", ["ownership"]),
        (fake, "unknown", []),
    ):
        record = trace.dry.inject(tmp_path / label, "controls", fail, dry.pod)
        assert record["faults"] == [dict(check=label, frames=frames, **{"class": "value"})]


@pytest.fixture
def ctx() -> Iterator[NS]:
    """Use synthetic tensors, inert stock outputs and no learned model."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with (
            patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}),
            patch.object(c, "WIDTH", 64),
            patch.object(c.net, "CLOSE", 4),
            patch.object(c.dm, "masks", return_value=({3}, {0})),
        ):
            engine = dry.Engine()
            adapter = NS(lora_int_id=1, lora_path="fixture", lora_name="U")
            bound = NS(check=lambda: None, request=lambda q: q.lora_path == "fixture")
            root = NS(engine=engine, runner=engine, adapter=adapter, bound=bound)
            driver = dry.Simulated(root, None, dry.Monitor(), 2)
            bank = c.vectors(torch.ones(64))
            refs = {k: {f: torch.ones(64) for f in c.FIELDS} for k in ("zero", "full")}
            inputs = dry.fixtures()
            yield NS(d=driver, e=engine, f=inputs, b={k: (bank, refs) for k in inputs})
    finally:
        torch.set_num_threads(threads)


def test_width_diagnostic(ctx: NS, tmp_path: Path) -> None:
    # Singleton logit drift remains visible without deciding same-layout isolation.
    orig = ctx.e.model.forward

    def width(**kw: Any) -> Any:
        return orig(**kw) + float(len(ctx.e.requests) == 1)

    ctx.e.model.forward = width
    with ctx.d.installed():
        panels.panel(ctx.d, tmp_path, "short", 6, ctx.f, ctx.b, {})
        panels.stagger(ctx.d, tmp_path, ctx.f, ctx.b)
    rec = json.loads((tmp_path / "short_6_mixed.json").read_text())
    for k in ("zero", "full"):
        assert not rec["width_delta"][k]["logits"]["exact"]
    assert rec["lanes"][0]["control"]["logits"]["exact"]
    assert rec["lanes"][1]["motion"]["readback"]["displacement"]["exact"]
    assert not rec["original_bystander"]["logits"]["exact"]
    for key in ("opening", "absent"):
        assert not json.loads((tmp_path / (key + "_width.json")).read_text())["logits"]["exact"]
    assert ctx.d.reused and ctx.d.mixed


@pytest.mark.parametrize("fault", ["mixed", "repeat", "sham", "reverse"])
def test_fault_saved_before_stop(ctx: NS, tmp_path: Path, fault: str) -> None:
    # A single corrupted bystander or replay must block advancement immediately.
    orig = ctx.e.model.forward
    serial = 6 + 6 * (1 + list(panels.assignments(6)).index(fault))

    def damage(**kw: Any) -> Any:
        y = orig(**kw)
        if ctx.d.serial == serial and ctx.d.step == 3:
            y[-1 if fault == "reverse" else 0, 0] += 1
        return y

    ctx.e.model.forward = damage
    with pytest.raises(ValueError, match="discrepancy"), ctx.d.installed():
        panels.panel(ctx.d, tmp_path, "short", 6, ctx.f, ctx.b, {})
    assert ctx.d.serial == serial
    report = json.loads((tmp_path / f"short_6_{fault}.json").read_text())
    assert not report["lanes"][-1 if fault == "reverse" else 0]["control"]["logits"]["exact"]


def test_signed_motion(ctx: NS) -> None:
    # Equal norm but opposite sign must fail independent displacement verification.
    rows = [panels.row(ctx.f["tool"], ctx.b["tool"][0], k) for k in ("zero", "full")]
    with ctx.d.installed():
        ctx.d.batch_run(rows)
    a, b = rows
    wrong = panels.movement(a.observed, b.observed, -b.vector)
    for verify in (panels.verify_motion, dry.audit.motion):
        with pytest.raises(ValueError, match="discrepancy"):
            verify(wrong, panels.fields("tool"))


@pytest.mark.parametrize(
    "fault", ["alias", "remap", "gather", "slots", "seed", "padding", "membership"]
)
def test_sealed_layout(ctx: NS, fault: str) -> None:
    # Even a same-size cache remap, changed seed or early compaction is invalid.
    def rows() -> list:
        return free.group(ctx.f, ctx.b, "ordinary", 6, 8, "mixed")

    expected = {
        "alias": "cache_alias",
        "remap": "cache_alias",
        "seed": "cohort_inputs",
        "gather": "cache_gather",
        "membership": "slot_map",
    }.get(fault, "layout_drift")
    with pytest.raises(ValueError, match=expected), ctx.d.installed():
        ctx.d.batch_run(rows(), series="fixture")
        group = rows()
        orig = ctx.e.prepare_inputs
        if fault == "slots":
            ctx.e.available.reverse()
        if fault == "seed":
            group[0].seed += 1

        def damage(schedule: Any) -> Any:
            b = orig(schedule)
            p = ctx.e.block_tables.block_tables[1].gpu
            if ctx.d.step == 1:
                if fault == "alias":
                    p[31] = p[30]
                if fault == "remap":
                    p[31] = 42
                if fault in ("alias", "remap"):
                    ctx.e.block_tables.input_block_tables[1] = p[b.idx_mapping]
                if fault == "gather":
                    ctx.e.block_tables.input_block_tables[1][0] = 42
                if fault == "padding":
                    b.num_reqs_after_padding += 1
                if fault == "membership":
                    b.req_ids.pop()
            return b

        ctx.e.prepare_inputs = damage
        ctx.d.batch_run(group, series="fixture")


def test_free_ends(ctx: NS, tmp_path: Path) -> None:
    # EOS at draw zero cannot contribute filler to replay. Cap-final pulses still fire.
    stock = ctx.e.stock

    def early(x: torch.Tensor, *args: Any) -> tuple:
        ids, processed = stock(x, *args)
        ids[:2] = c.net.EOS
        return ids, processed

    ctx.e.sampler.sample = early
    with ctx.d.installed():
        hand = free.probes(ctx.d, tmp_path, ctx.f, ctx.b)
    assert len(hand) == 192 and ctx.d.matches == 36
    for offset in (96, 128, 160):
        for _, _, ids, events in hand[offset : offset + 2]:
            assert not ids and not events
        assert hand[offset + 2][2] == [2, 3]
        assert hand[offset + 4][2] == [2, 3, 2, 4]
    assert hand[128 + 6][3][c.LATE] == 3
    assert ctx.d.pulses > 0


def test_free_equality(ctx: NS) -> None:
    # Ignore only the active post-event continuation, never the event prediction.
    a, b = free.group(ctx.f, ctx.b, "ordinary", 2, 8, "mixed")
    a.cap = b.cap = 8
    with ctx.d.installed():
        ctx.d.batch_run([a, b])
    assert free.compare(a, b, True) == (2, 0)
    b.raw[1][0] += 1
    assert free.compare(a, b, True) == (2, 1)
    b.ids[0] += 1
    with pytest.raises(ValueError, match="paired_history"):
        free.compare(a, b, True)


def test_capacity() -> None:
    # A fast synthetic lane count or an early stop cannot buy useful rate.
    large = {k: dict(steps=v, ticks=100, seconds=1) for k, v in free.FLOORS.items()}
    assert free.viability(large)["practical"]
    for k in large:
        for bad in ({"steps": free.FLOORS[k] - 1}, {"ticks": 10}):
            assert not free.viability(large | {k: large[k] | bad})["practical"]


def test_stop_before_long(ctx: NS, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Economic failure must stop the worker before the expensive long event.
    w = dry.worker
    monkeypatch.setattr(w.public, "parity", lambda _: {})
    monkeypatch.setattr(w, "probes", lambda *a: [])
    monkeypatch.setattr(w, "stagger", lambda *a: None)
    visited = []

    def panel(*args: Any) -> tuple:
        visited.append(args[2])
        return ()

    monkeypatch.setattr(w, "panel", panel)
    original = ctx.d.batch_run

    def slow(*args: Any, **kw: Any) -> float:
        original(*args, **kw)
        return 5000

    monkeypatch.setattr(ctx.d, "batch_run", slow)
    monkeypatch.setattr(free, "WORK", ((2, 1024),))
    with pytest.raises(ValueError, match="economic_stop"):
        w.serve(ctx.d, tmp_path, ctx.f, ctx.b, NS(mark=lambda _: None))
    assert visited == ["short", "tool", "terminal", "short"]
    assert not json.loads((tmp_path / "viability.json").read_text())["practical"]


def test_long_controls(ctx: NS, tmp_path: Path) -> None:
    # The long cross-width logit difference survives. A within-width sham fault still stops.
    orig = ctx.e.model.forward

    def single(**kw: Any) -> Any:
        return orig(**kw) + float(len(ctx.e.requests) == 1)

    ctx.e.model.forward = single
    with ctx.d.installed():
        panels.long_controls(ctx.d, tmp_path, ctx.f["tool"], ctx.b["tool"][0])
    assert ctx.d.serial == 5 and ctx.d.pulses == 1
    assert not json.loads((tmp_path / "long_bare_width.json").read_text())["logits"]["exact"]

    def damage(**kw: Any) -> Any:
        y = orig(**kw)
        if ctx.d.step == 5:
            y[2, 0] += 1
        return y

    sub = tmp_path / "failed"
    sub.mkdir()
    ctx.e.model.forward = damage
    with pytest.raises(ValueError, match="discrepancy"), ctx.d.installed():
        panels.long_controls(ctx.d, sub, ctx.f["tool"], ctx.b["tool"][0])
    assert ctx.d.serial == 9 and (sub / "long_four.json").exists()
