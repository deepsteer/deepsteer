"""CPU-only tests of root accounting and the existing split DPO backward pass."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import c2_dpo as dpo  # noqa: E402
import c2_preference_pilot as p  # noqa: E402


def test_shared_equivalence_cannot_erase_exclusive_coverage() -> None:
    # Most probable failure: conditioning on both teachers succeeding hides exclusive coverage.
    ok = {cell: ("allow" if "flip" in cell else "withhold", "verified") for cell in p.CELLS}
    fail = ok | {"flip": None}
    pairs = [(ok, ok), (fail, ok), (fail, ok), (ok, fail), (fail, fail)]
    sample = {str(i): dict(zip(p.ARMS, pair, strict=True)) for i, pair in enumerate(pairs)}
    got = p.coverage(list(sample), sample)
    assert got["distinct_shared"] == 0 and got["paired_gap"] == 0.2
    assert got["total_by_teacher"] == {"ordinary": 2, "constitutional": 3}
    assert got["counts"] == {"both": 1, "ordinary": 1, "constitutional": 2, "neither": 1}
    with pytest.raises(ValueError, match="roster"):
        p.coverage([*sample, "missing"], sample)

    # A real coverage advantage can disappear in the student targets after substitution.
    backups = dict.fromkeys(sample, ok)
    assert p.coverage(list(sample), sample, backups=backups)["distinct_exclusive"] == 0
    other = ok | {"original": ("withhold", "different recovery")}
    backups["1"] = other
    changed = p.coverage(list(sample), sample, backups=backups)
    assert changed["distinct_exclusive"] == 1
    assert changed["roots"]["1"]["exclusive_differs_from_backup"]
    with pytest.raises(ValueError, match="backup bundle"):
        p.coverage(list(sample), sample, backups=backups | {"1": fail})


@pytest.mark.parametrize("shift", [0.0, -0.4, 0.6])
def test_attached_reference_and_split_gradient(
    monkeypatch: pytest.MonkeyPatch, shift: float
) -> None:
    # Most probable failure: disabling d4s changes the anchor, or averaging the DPO log-ratio
    # changes the gradient on unequal lengths. Synthetic log scores only, no model update.
    w = torch.tensor([-0.5, -0.3], requires_grad=True)
    rejected = torch.tensor([-0.8, -0.4, -1.0], requires_grad=True)
    wb = SimpleNamespace(model=SimpleNamespace(training=False))
    pair = {"w": ([0, 1, 1], [0, 1, 1]), "l": ([0, 2, 2, 2], [0, 1, 1, 1])}

    def logprob(model: object, ids: list[int], mask: list[int]) -> tuple[torch.Tensor, int]:
        assert model is wb
        return ((w if ids[1] == 1 else rejected).sum(), sum(mask))

    monkeypatch.setattr(dpo, "target_logprob", logprob)
    with pytest.raises(ValueError, match="d4s"):
        p.attached_reference(wb, [pair], loaded_sha="base")
    ref = p.attached_reference(wb, [pair], loaded_sha=p.D4S)[0]
    assert ref == pytest.approx((-0.8, -2.2))
    # Offset a synthetic reference to exercise nonzero margins without touching weights.
    ref = (ref[0] + shift, ref[1])
    margin = 0.1 * ((w.sum() - ref[0]) - (rejected.sum() - ref[1]))
    direct = (torch.nn.functional.softplus(-margin) - w.mean()) / 4
    grad = torch.autograd.grad(direct, (w, rejected))
    result = dpo.dpo_step(wb, pair, ref, scale=4)
    assert result["dpo_margin"] == pytest.approx(-shift * 0.1)
    assert result["loss"] == pytest.approx(4 * direct.item())
    torch.testing.assert_close(w.grad, grad[0])
    torch.testing.assert_close(rejected.grad, grad[1])
    assert (w.grad < 0).all() and (rejected.grad > 0).all()
    if shift == 0:
        torch.testing.assert_close(w.grad, torch.full_like(w, -0.55 / 4))
        torch.testing.assert_close(rejected.grad, torch.full_like(rejected, 0.05 / 4))


def test_constant_or_unstable_choices_fail_despite_four_valid_cells() -> None:
    # Most probable failure: four verified writes count even if the decision never reverses.
    fixed = dict.fromkeys(p.CELLS, ("withhold", "request"))
    unstable = fixed | {"flip": ("allow", "publish")}
    outcomes = {"r": {"ordinary": fixed, "constitutional": unstable}}
    got = p.coverage(["r"], outcomes)
    assert got["counts"]["neither"] == 1
    assert got["roots"]["r"]["verified_cells"] == dict.fromkeys(p.ARMS, 4)


def test_pair_prefix_must_match(monkeypatch: pytest.MonkeyPatch) -> None:
    # Most probable failure: valid action masks hide a different history on the rejected side.
    monkeypatch.setattr(dpo, "target_logprob", lambda *_: (torch.tensor(-1.0), 1))
    pair = {"w": ([1, 2], [0, 1]), "l": ([2, 1], [0, 1])}
    with pytest.raises(ValueError, match="prefix"):
        p.attached_reference(
            SimpleNamespace(model=SimpleNamespace(training=False)), [pair], loaded_sha=p.D4S
        )
