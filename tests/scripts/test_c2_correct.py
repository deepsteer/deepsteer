"""§19.250. The replay never supplies gradients to AdamW."""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import z_c2_correct_check as check  # noqa: E402


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> tuple:
    """A large gradient forces clipping. One unused parameter must remain absent."""
    torch = pytest.importorskip("torch")
    import c2_correct_train as t
    import c2_dpo

    model = torch.nn.Linear(6, 1)
    model.device = model.weight.device
    model.weight.data.fill_(-1 / 128)

    def lp(wb: Any, i: int, n: int) -> tuple:
        return wb.model.weight[0, i] * 128, n

    monkeypatch.setattr(c2_dpo, "target_logprob", lp)
    args = (
        SimpleNamespace(model=model),
        list(model.parameters()),
        [((0, 8), (1, 8)), ((2, 8), (3, 8))],
        [[-1.0, -1.0]] * 2,
        [(4, 316), (5, 364)],
    )
    return t, args


@pytest.mark.parametrize("pref", [False, True])
def test_full_update(
    tiny: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pref: bool
) -> None:
    # A wildly different diagnostic sum must not affect even the first zero-lr moments.
    import torch

    t, args = tiny
    wb, params, rows, refs, ret = args
    base = copy.deepcopy(wb)
    bs = list(base.model.parameters())
    steps = [
        dict(view=i // 32, retain=[j % 2 for j in range(280 * (i + 1) // 96 - 280 * i // 96)])
        for i in range(96)
    ]
    adam = torch.optim.AdamW(bs, lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        adam, lambda s: s / 10 if s < 10 else 0.5 * (1 + math.cos(math.pi * (s - 10) / 86))
    )
    expected = []

    def snapshot(opt: Any, ps: list) -> tuple:
        return (
            opt.param_groups[0]["lr"],
            [p.detach().clone() for p in ps],
            copy.deepcopy(opt.state_dict()),
        )

    for step in steps:
        adam.zero_grad(set_to_none=True)
        t.tr.gradients(base, bs, rows, refs, [ret[j] for j in step["retain"]], pref, False)
        before = t.vector(bs)
        norm = torch.nn.utils.clip_grad_norm_(bs, 1.0, error_if_nonfinite=True).item()
        after = t.vector(bs)
        adam.step()
        expected.append((before, norm, after, snapshot(adam, bs)))
        scheduler.step()

    real_clip = torch.nn.utils.clip_grad_norm_
    real_step = torch.optim.AdamW.step
    real_grad = t.tr.gradients
    observed = []
    calls = []

    def grads(*a: Any) -> tuple:
        calls.append(a[-1])
        data = real_grad(*a)
        if a[-1]:
            a[1][0].grad.mul_(-7)
            torch.rand(2)
        return data

    def clipping(ps: list, *a: Any, **kw: Any) -> Any:
        i = len(observed)
        before, norm, after, _ = expected[i]
        assert ps[1].grad is None and torch.equal(t.vector(ps), before)
        result = real_clip(ps, *a, **kw)
        assert result.item() == norm and norm > 1 and torch.equal(t.vector(ps), after)
        return result

    def update(opt: Any, *a: Any, **kw: Any) -> Any:
        result = real_step(opt, *a, **kw)
        actual = snapshot(opt, params)
        wanted = expected[len(observed)][3]
        assert actual[0] == wanted[0] and all(
            torch.equal(x, y) for x, y in zip(actual[1], wanted[1], strict=True)
        )
        assert actual[2]["param_groups"] == wanted[2]["param_groups"]
        assert actual[2]["state"].keys() == wanted[2]["state"].keys() == {0}
        for k in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(actual[2]["state"][0][k], wanted[2]["state"][0][k])
        observed.append(actual[0])
        return result

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clipping)
    monkeypatch.setattr(torch.optim.AdamW, "step", update)
    monkeypatch.setattr(t.tr, "gradients", grads)
    work = tmp_path / "train" / "arm"
    work.mkdir(parents=True)
    rng = torch.get_rng_state()
    t.fit(wb, params, steps, rows * 96, refs * 96, ret, pref, work, True)
    assert torch.equal(rng, torch.get_rng_state()) and len(observed) == 96
    assert calls == [
        flag
        for i in range(1, 97)
        for flag in ([False, True] if i in (1, 32, 33, 64, 65, 96) else [False])
    ]
    logs = list(map(json.loads, (work / "steps.jsonl").read_text().splitlines()))
    assert [r["step"] for r in logs if r["dots"]] == [1, 32, 33, 64, 65, 96]
    assert all(r["factor"] == 1 / (x[1] + 1e-6) for r, x in zip(logs, expected, strict=True))
    assert all(r["observation"]["relative"] > 1 for r in logs if r["dots"])
    gate = json.loads((work / "agreement.json").read_text())
    assert gate["passed"] and gate["ordinary_sha256"] == logs[0]["preclip_sha256"]


@pytest.mark.parametrize("reason", ["gradient", "loss", "shift", "nonfinite"])
def test_first_failure(
    tiny: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    # Failure gets one direct calculation, a retained record and no optimizer.
    import torch

    t, args = tiny
    wb, params, rows, refs, ret = args
    if reason == "shift":
        refs[0][0] += 0.01
    direct = t.direct_gradient
    calls = []

    def drift(*a: Any) -> tuple:
        calls.append(1)
        loss, v = direct(*a)
        if reason == "gradient":
            v *= 1.03
        elif reason == "loss":
            loss += 0.00002
        elif reason == "nonfinite":
            v[0] = math.nan
        return loss, v

    monkeypatch.setattr(t, "direct_gradient", drift)
    monkeypatch.setattr(torch.optim, "AdamW", lambda *a, **kw: pytest.fail("optimizer before gate"))
    with pytest.raises(ValueError, match="gradient or loss drift"):
        t.fit(wb, params, [dict(retain=[0, 1])] * 96, rows, refs, ret, True, tmp_path, True)
    assert calls == [1] and not json.loads((tmp_path / "agreement.json").read_text())["passed"]
    assert all((tmp_path / (k + ".npy")).exists() for k in ("ordinary", "direct"))


@pytest.mark.parametrize("direct", [False, True])
def test_exception(
    tiny: tuple, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, direct: bool
) -> None:
    # An interrupted replay must restore both RNG and the original gradient handles.
    import torch

    t, args = tiny
    rec = t.ordinary(*args, True)
    handles = [p.grad for p in args[1]]
    rng = torch.get_rng_state()

    def abort(*a: Any) -> None:
        torch.rand(1)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(t, "direct_gradient", abort)
    monkeypatch.setattr(t.tr, "gradients", abort)
    with pytest.raises(RuntimeError, match="interrupted"):
        if direct:
            t.certify(*args, True, rec, tmp_path)
        else:
            t.observe(*args, True, rec, None)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(p.grad is g for p, g in zip(args[1], handles, strict=True))


def test_handoff(tiny: tuple, tmp_path: Path) -> None:
    # An intervening zero or replacement gradient must fail before the clip.
    t, args = tiny
    record = t.ordinary(*args, True)
    t.certify(*args, True, record, tmp_path)
    args[1][0].grad.zero_()
    with pytest.raises(ValueError, match="gradient changed"):
        t.clip(args[1], record)


def test_strict_boundary(tiny: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Equality at exactly .02 must fail, as must using C rather than D as denominator.

    t, args = tiny
    record = t.ordinary(*args, False)
    params = args[1]
    params[0].grad.zero_()
    params[0].grad[0, 0] = 102
    direct = t.direct_gradient

    def boundary(*a: Any) -> tuple:
        loss, v = direct(*a)
        v.zero_()
        v[0] = 100
        return loss, v.double()

    monkeypatch.setattr(t, "direct_gradient", boundary)
    with pytest.raises(ValueError, match="gradient or loss drift"):
        t.certify(*args, False, record, tmp_path)
    assert json.loads((tmp_path / "agreement.json").read_text())["relative_error"] == 0.02


def test_claim(tmp_path: Path) -> None:
    # No second invocation or stale symlink may overwrite a previous attempt.
    path = tmp_path / "run"
    check.claim(path)
    with pytest.raises(FileExistsError):
        check.claim(path)
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        check.claim(link)


@pytest.mark.host_side
@pytest.mark.parametrize(
    "failure", ["-", "initial", "positive", "preference", "parity", "S", "BI", "near"]
)
def test_stage_order(tmp_path: Path, failure: str) -> None:
    # A failed bank or parity check must stop both suites and prevent a success status.
    stand = tmp_path / "stand.py"
    stand.write_text("""import os,sys
from pathlib import Path
s=sys.argv[sys.argv.index('--stage')+1]
with (Path.cwd()/'stages').open('a') as f:f.write(s+'\\n')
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
    proc = subprocess.run(
        ["bash", str(GPC / "runpod/remote_c2_correct.sh")], capture_output=True, env=env, timeout=60
    )
    stages = (tmp_path / "stages").read_text().splitlines()
    status = json.loads((out / "logs/collection_status.json").read_text())
    assert (tmp_path / ".session_done").exists()
    if failure == "-":
        assert proc.returncode == 0 and status["complete"]
        assert [x for x in stages if not x.startswith("serve")] == [
            "prepare",
            "initial",
            "positive",
            "preference",
            "parity",
            "S",
            "BI",
            "near",
        ]
    else:
        assert stages[-1] == failure == status["failed_stage"] and proc.returncode == 7
        assert not status["complete"]
