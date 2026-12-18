"""A96 regression at the production stack, with no GPU, shell or model required."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import c2_reach_a96 as fix  # noqa: E402
import c2_reach_run as base  # noqa: E402


def fixture(cls: type, path: Path) -> fix.Session:
    """Construct only the state needed by the real non-scripted block."""
    s = cls.__new__(cls)
    s.out, s.dry, s.tok, s.vocab, s.m = path, False, None, None, None
    s.z, s.calls, s.remaining = torch.zeros(32), 0, 984
    s.zero, s.next_zero, s.project = [{}, {}], {}, Mock()
    return s


@pytest.mark.parametrize("site", fix.SITES)
@pytest.mark.parametrize("turn", [0, 1, 2])
def test_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turn: int, site: str) -> None:
    # A96: first and second continuations used a truthy map containing None.
    case = base.tools.fixtures()[1]
    i = case["id"]
    past = case["commands"][:turn]
    monkeypatch.setattr(base.net, "prompt", lambda tok, msgs: [1, len(msgs)])
    trace = base.model.Trace([1, 4 + 2 * turn], [2, 3], {site: 0}, {}, None)
    sampler = Mock(return_value=[trace])
    monkeypatch.setattr(base.model, "sample", sampler)
    for cls in (fix.Frozen, fix.Session):
        s = fixture(cls, tmp_path)
        args = ([case], 1, None, "zero", {i: None} if past else None, past)
        if cls is fix.Frozen and past:
            with pytest.raises(TypeError, match="NoneType"):
                s.block(*args)
            sampler.assert_not_called()
        else:
            s.zero[1].update(s.block(*args))
            assert torch.equal(sampler.call_args.args[-1], s.z[None])
            sampler.reset_mock()
        # A valid active tensor survives assembly unchanged on both implementations.
        vec = torch.arange(32).float()
        s.block([case], 1, site, "full", {i: vec}, past)
        assert torch.equal(sampler.call_args.args[-1], vec[None])
        assert sampler.call_args.args[4] == [base.data.seed(f"1/{i}/{turn}")]
        sampler.reset_mock()
        # The predecessor silently assembled zeros on an absent active map.
        if cls is fix.Frozen:
            s.block([case], 1, site, "full", None, past)
            assert torch.equal(sampler.call_args.args[-1], s.z[None])
            sampler.reset_mock()
    for bad in (None, {}, {i: None}, {"other": vec}):
        with pytest.raises(ValueError, match="missing active intervention tensor"):
            s.block([case], 1, site, "full", bad, past)
    for bad in (vec[:-1], vec * float("nan")):
        with pytest.raises(ValueError, match="invalid active intervention tensor"):
            s.block([case], 1, site, "full", {i: bad}, past)
    with pytest.raises(ValueError, match="unexpected baseline"):
        s.block([case], 1, None, "zero", {i: vec}, past)
    sampler.assert_not_called()


def test_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    # A low allocated peak does not imply free device memory.
    stats = {
        "allocated_bytes.all.current": 10,
        "allocated_bytes.all.peak": 18,
        "reserved_bytes.all.current": 93,
        "reserved_bytes.all.peak": 96,
        "inactive_split_bytes.all.current": 8,
        "num_alloc_retries": 4,
        "num_ooms": 0,
    }
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2, 100))
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: stats)
    row = fix.memory()
    assert [row[k] for k in ("allocated", "peak_allocated", "reserved", "peak_reserved")] == [
        10,
        18,
        93,
        96,
    ]
    assert row["device_free"] == 2 and row["retries"] == 4 and not row["ooms"]
