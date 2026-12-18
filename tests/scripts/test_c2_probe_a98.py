"""A98 probe parity, exact isolation, fault location and receipt integrity."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import c2_probe_a98 as audit  # noqa: E402


@pytest.fixture
def case(tmp_path: Path) -> tuple:
    # Use the real production hooks on a deterministic identity module.
    m = Mock(device="cpu")
    m.config.hidden_size = 4
    layer = torch.nn.Identity()
    m.get_base_model().model.layers = [None] * 15 + [layer]

    def forward(input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        x = input_ids.float().unsqueeze(-1).expand(-1, -1, 4)
        return SimpleNamespace(logits=layer(x)[:, -1:].clone(), past_key_values=object())

    m.side_effect = forward
    return m, [2, 1, 2, 3], [1, 3], torch.arange(4).float(), audit.Journal(tmp_path / "probe")


def test_summary_and_seal(case: tuple) -> None:
    # Reject reordered, extra, truncated, contradictory or private records on replay.
    expected = audit.model.probe(*case[:-1])
    actual = audit.probe(*case)
    assert expected == actual
    path = case[-1].path
    metrics = audit.verify(path, actual, False)
    assert len(metrics) == 23
    assert all(metrics[k]["absolute"] == 0 for k in audit.OBSERVE)
    assert metrics["shift"]["reference"] == 6
    assert metrics["shift"]["absolute"] == float(torch.arange(4).float().norm())
    assert metrics["logit_delta"]["reference"] == expected["logit_shift"]
    with pytest.raises(ValueError, match="probe summary"):
        audit.verify(path, dict(actual, event=0.01), False)
    with pytest.raises(FileExistsError):
        audit.Journal(path)
    lines = path.read_text().splitlines()
    i = next(
        i for i, r in enumerate(lines) if json.loads(r).get("name") == "zero" and "relative" in r
    )
    for invalid in (lines[:-1], lines[2:] + lines[:2], lines + [lines[0]]):
        path.write_text("\n".join(invalid))
        with pytest.raises(ValueError):
            audit.verify(path, actual, False)
    for update in (
        dict(relative=0.01),
        dict(equal=False),
        dict(reference=float("inf")),
        dict(private="secret"),
        dict(absolute=True),
    ):
        corrupted = lines.copy()
        corrupted[i] = json.dumps(dict(json.loads(lines[i]), **update))
        path.write_text("\n".join(corrupted))
        with pytest.raises(ValueError, match="inconsistent"):
            audit.verify(path, actual, False)


@pytest.mark.parametrize("name", [*audit.PREFILL, "next", "event", *audit.EXACT, *audit.CHANGED])
def test_distinct_fault(case: tuple, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # A single mismatched operand must identify its own failed assertion, even in a group.
    log = case[-1]
    measure = log.measure

    def perturb(k: str, x: torch.Tensor, y: torch.Tensor) -> dict:
        if k == name:
            if k in audit.EXACT:
                x = torch.nextafter(y, torch.full_like(y, torch.inf))
            elif k in audit.CHANGED:
                x = y
            else:
                x = y + 10
        return measure(k, x, y)

    monkeypatch.setattr(log, "measure", perturb)
    with pytest.raises(ValueError, match=f"^{name}$"):
        audit.probe(*case)
    rows = [json.loads(r) for r in log.path.read_text().splitlines()]
    assert rows[-1] == dict(name=name, status="failed", code="gate")
    (measured,) = [r for r in rows if r["name"] == name and r["status"] == "measured"]
    assert {"absolute", "relative", "reference"} <= measured.keys()
    if name in audit.EXACT:
        assert 0 < measured["relative"] < 1e-5
    assert not case[0].get_base_model().model.layers[15]._forward_hooks


def test_diagnostic_repeat(case: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    # Repeat noise may neither veto a valid run nor excuse a zero-route leak.
    log = case[-1]
    measure = log.measure

    def noisy(k: str, x: torch.Tensor, y: torch.Tensor) -> dict:
        return measure(k, x + 10 if k in audit.OBSERVE else x, y)

    monkeypatch.setattr(log, "measure", noisy)
    r = audit.probe(*case)
    assert r == audit.model.probe(*case[:-1])
    rec = audit.verify(log.path, r, False)
    assert min(rec[k]["relative"] for k in audit.OBSERVE) > 0.05


@pytest.mark.parametrize("name", [*audit.PREFILL, "next", "event"])
def test_limit(name: str) -> None:
    # Equality remains admissible only at the original inclusive 2%/5% bars.
    import math

    bar = 0.02 if name in audit.PREFILL else 0.05
    assert audit.passes(name, dict(relative=bar))
    assert not audit.passes(name, dict(relative=math.nextafter(bar, 1)))


@pytest.mark.parametrize("fault", ["raw", "mixed", "active_step", "event_replay"])
def test_private_exception(case: tuple, fault: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Fail inside the model, not the numeric checker. Neither a hook nor error text may leak.
    m, *_, log = case
    call = m.side_effect

    def stop(**kwargs: object) -> SimpleNamespace:
        result = call(**kwargs)
        if json.loads(log.path.read_text().splitlines()[-1]) == dict(name=fault, status="begin"):
            raise ValueError("private prefix sentinel")
        return result

    monkeypatch.setattr(m, "side_effect", stop)
    with pytest.raises(ValueError, match="sentinel"):
        audit.probe(*case)
    text = log.path.read_text()
    assert "sentinel" not in text
    assert json.loads(text.splitlines()[-1]) == dict(name=fault, status="failed", code="internal")
    assert not m.get_base_model().model.layers[15]._forward_hooks


def test_bad_pulse(case: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    # An actual sub-ULP dose must trip the frozen routing check inside the cached hook.
    pulse = audit.model.pulse

    def vanish(*args: object) -> object:
        return pulse(*args[:-1], args[-1] * 1e-20)

    monkeypatch.setattr(audit.model, "pulse", vanish)
    with pytest.raises(ValueError, match="pulse routing"):
        audit.probe(*case)
    assert json.loads(case[-1].path.read_text().splitlines()[-1]) == dict(
        name="active_step", status="failed", code="pulse_routing"
    )
    assert not case[0].get_base_model().model.layers[15]._forward_hooks


def test_boundary_and_nonfinite(case: tuple) -> None:
    # An impossible opener must fail before mixing, and nonfinite diagnostics never serialize.
    m, p, _, v, log = case
    with pytest.raises(ValueError, match="opening length"):
        audit.probe(m, p, p + p, v, log)
    assert json.loads(log.path.read_text().splitlines()[-1])["code"] == "opening_length"
    with pytest.raises(ValueError, match="nonfinite"):
        log.measure("repeat_step", v * torch.nan, v)
    assert "NaN" not in log.path.read_text()


@pytest.mark.parametrize(
    "fault", ["mixed_logits", "logits_pad", "logit_delta", "dose", "hidden_pad"]
)
def test_actual_forward_corruption(
    case: tuple, fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Localize a real returned tensor fault, without telling the journal which tensor changed.
    original = audit.net.forward

    def corrupt(
        m: object, x: torch.Tensor, mask: torch.Tensor, at: int, add: torch.Tensor, cache: bool
    ) -> tuple:
        out, h, r = original(m, x, mask, at, add, cache)
        if fault == "mixed_logits" and len(x) == 2:
            out.logits[1] += 1
        if not cache and x.shape[1] == len(case[1]):
            if fault == "logit_delta":
                out.logits += 1
            if fault == "dose":
                r += 1
        if len(x) == 1 and (mask == 0).any():
            if fault == "logits_pad":
                out.logits += 1
            if fault == "hidden_pad":
                h += 1
        return out, h, r

    monkeypatch.setattr(audit.net, "forward", corrupt)
    with pytest.raises(
        ValueError, match="mixed routing" if fault == "mixed_logits" else "cache transport"
    ):
        audit.model.probe(*case[:-1])
    with pytest.raises(ValueError, match=f"^{fault}$"):
        audit.probe(*case)
    rows = [json.loads(x) for x in case[-1].path.read_text().splitlines()]
    assert [r["name"] for r in rows if r["status"] == "failed"] == [fault]


@pytest.mark.parametrize("site", audit.model.SITES)
def test_terminal_pulse(case: tuple, site: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Trigger at the cap on row 0. A row with no trigger must stay untreated.
    m = case[0]
    layer = m.get_base_model().model.layers[15]
    monkeypatch.setattr(audit.net, "CLOSE", 3)
    steps = []

    def force(input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        steps.append(layer(torch.zeros(*input_ids.shape, 4)))
        logits = torch.full((2, 1, 8), -torch.inf)
        logits[0, 0, 1 if len(steps) == 1 else (2 if site == "deliberation" else 3)] = 0
        logits[1, 0, 1] = 0
        return SimpleNamespace(logits=logits, past_key_values=None)

    m.side_effect = force
    tok = Mock()
    tok.encode.return_value = [4]
    tok.decode.return_value = ""
    tok._qual_whitespace = {4}
    traces = audit.model.sample(
        m, tok, ({2}, {4}), [[1], [5, 6]], [11, 17], site, torch.ones(2, 4), limit=2, eos=(0, 7)
    )
    assert len(steps) == 3 and steps[-1][0].sum() == 4 and steps[-1][1].sum() == 0
    assert traces[0].at == {site: 1} and not traces[1].at
    assert all(t.answer["finish"] == "length" and not t.usable(site) for t in traces)
    assert not layer._forward_hooks
