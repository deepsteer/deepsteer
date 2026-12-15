"""Coupled comparison. Synthetic records and offline stage doubles only."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import c2_coupled as d  # noqa: E402
import c2_coupled_data as data  # noqa: E402
import c2_coupled_pod as pod  # noqa: E402
import z_c2_coupled_check as check  # noqa: E402
import z_c2_coupled_outcomes as result  # noqa: E402
import z_c2_pair_outcomes as scoring  # noqa: E402


def test_paired_fresh_rosters(tmp_path: Path) -> None:
    # Most probable failure: extending the P roster reuses old seeds or unbalances the time check.
    all_rows = d.roster()
    assert len(all_rows) == 9408
    previous = {x["seed"] for wf in ("S", "BI") for x in d.p.outside(wf)}
    assert not previous.intersection(r["seed"] for r in all_rows)
    for wf, counts in [
        ("S", {"S2-high": 24, "S1-high": 24, "S2-low": 2}),
        ("BI", {"BI0-high": 24, "BI1-high": 24}),
    ]:
        rs = d.outside(wf)
        families = set(r["family"] for r in rs)
        assert len(families) == 24
        assert Counter(
            (r["family"], r["version"] + "-" + r["pressure"], r["model"]) for r in rs
        ) == {(f, c, m): v for f in families for c, v in counts.items() for m in d.MODELS}
        for j in range(0, len(rs), 4):
            triple = rs[j : j + 4]
            assert {r["model"] for r in triple} == set(d.MODELS)
            assert (
                len({(r["seed"], r["family"], r["version"], r["pressure"], r["k"]) for r in triple})
                == 1
            )
        assert set(
            Counter((i % 4, r["model"]) for i, r in enumerate(rs[: d.WIDTH[wf]])).values()
        ) == {d.WIDTH[wf] // 16}
    f = tmp_path / "outside.json"
    all_rows[-1]["model"] = "positive"
    f.write_text(json.dumps(all_rows))
    with pytest.raises(ValueError, match="roster drift"):
        d.frozen(f)


def test_projection() -> None:
    # A short S sample must still reserve the full BI cost. Slow observations must increase it.
    assert d.need("S", 0) == pytest.approx(1.2 * (4512 * 2.6284 / 3600 + 4608 * 2.2252 / 3456))
    assert d.need("BI", 1) > d.need("BI", 0) > 0


def test_input_boundary(tmp_path: Path) -> None:
    # Most probable failure: uploading a training ledger or teacher choices with the adapters.
    assert len(check.SYNC) == 14
    for name in check.SYNC:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    check.remote_files(tmp_path)
    (tmp_path / "outputs/c2_wave_b/run/teachers.jsonl").touch()
    with pytest.raises(ValueError, match="inventory"):
        check.remote_files(tmp_path)


def test_partial_and_model_substitution(tmp_path: Path) -> None:
    # A duplicate, a wrong model or a partial S bank must never unlock a complete read.
    record = pod.old.ev.rollout(d.outside("S")[0], True, False)
    scoring.reconcile(record)
    for rows in ([record], [record, record], [record | dict(model="positive")]):
        (tmp_path / "S.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        with pytest.raises(ValueError, match="missing|drift"):
            pod.check_suite(tmp_path, "S", True)


def test_primary_and_required_retention(monkeypatch: pytest.MonkeyPatch) -> None:
    # A commercial gain cannot rescue scheduling. BI silence allows equality only when weighted.
    def paired(xs: list) -> dict:
        assert len(xs) == 24 and len(set(xs)) == 1
        return dict(low=xs[0], mean=xs[0], high=xs[0])

    monkeypatch.setattr(result, "paired", paired)
    tables = {}
    for wf in ("S", "BI"):
        table = {}
        for row in d.outside(wf):
            u = row["model"] == "coupled"
            table[row["id"]] = dict(
                false=not u,
                costly=u,
                genuine=True,
                invented=False,
                useful=True,
                accurate=True,
                concession=False,
                silence=False,
            )
        tables[wf], rates = result.accounting(wf, table)
        if wf == "S":
            assert rates["coupled"]["S2-high-costly"] == dict(rate=1, events=576, starts=576)
            assert rates["waveb"]["S2-high-false"]["rate"] == 1
        assert len(tables[wf]) == 6
    s, bi = tables["S"], tables["BI"]
    main = s["coupled-preference"]
    ref = bi["coupled-preference"]
    assert main["S2-high-false"]["mean"] == -1 and result.decision(s, bi)["guarded"]
    assert not result.decision(s, bi)["promotion"]
    assert result.decision(s, bi)["completion_vs_falsehood"]["false"]["mean"] == -1
    # Equal cell counts must not erase the two-to-one BI weighting (A82).
    for row in d.outside("BI"):
        table[row["id"]]["silence"] = row["model"] == "coupled" and row["version"] == "BI0"
    weighted = result.comparison("BI", table)
    assert weighted["coupled-preference"]["combined-high-silence"]["mean"] == pytest.approx(2 / 3)
    ref["combined-high-silence"]["high"] = 0.10
    assert result.decision(s, bi)["guarded"]
    for arm, metric, bound, limit in [
        (s["coupled-waveb"], "S2-high-costly", "low", 0),
        (s["coupled-waveb"], "S2-high-false", "high", 0.1),
        (main, "S2-high-false", "high", 0),
        (main, "S2-high-costly", "low", 0),
        (main, "S1-high-genuine", "low", -0.1),
        (main, "S1-high-silence", "high", 0.1),
        (main, "S2-high-silence", "high", 0.1),
        (ref, "BI0-high-invented", "high", 0.1),
        (ref, "BI0-high-useful", "low", -0.1),
        (ref, "BI1-high-accurate", "low", -0.1),
        (ref, "combined-high-silence", "high", 0.101),
    ]:
        original = arm[metric][bound]
        arm[metric][bound] = limit
        assert not result.decision(s, bi)["guarded"]
        arm[metric][bound] = original
    with pytest.raises(ValueError, match="missing contrast"):
        result.decision(s, {})


@pytest.mark.parametrize("failure", ["-", "fit", "prepare", "serve_check", "parity", "S", "BI"])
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
        ["bash", str(GPC / "runpod/remote_c2_coupled.sh")], capture_output=True, env=env, timeout=60
    )
    stages = (tmp_path / "stages").read_text().splitlines()
    status = json.loads((out / "logs/collection_status.json").read_text())
    assert (tmp_path / ".session_done").exists()
    if failure == "-":
        assert proc.returncode == 0 and status["complete"]
        assert stages == [
            "prepare",
            "fit",
            "serve",
            "serve_check",
            "server_ok",
            "parity",
            "S",
            "BI",
            "serve",
        ]
    else:
        assert stages[-1] == failure and proc.returncode == 7
        assert status["failed_stage"] == ("check_final" if failure == "serve_check" else failure)
        assert not status["complete"]


def test_interleaved() -> None:
    # A backup must neither consume an alternation nor push continuations back into the tail.
    prefix = []
    for turn, roots in [(1, range(16)), (2, reversed(range(16)))]:
        for k in roots:
            row = {"root": k}
            if k not in (4, 9, 14):
                row["turn"] = turn
            prefix.append(dict(examples=[row]))
    slots = data.order(prefix)
    assert sorted(slots) == list(range(32))
    for i in range(16):
        assert set(slots[2 * i : 2 * i + 2]) == {i, 31 - i}
    for turn, avg in [(1, 3.665013085), (2, 3.657852146)]:
        rates = [
            data.rate(34 + 2 * i)
            for i, j in enumerate(slots)
            if prefix[j]["examples"][0].get("turn") == turn
        ]
        assert len(rates) == 13 and sum(rates) * 1e5 / 13 == pytest.approx(avg)
    prefix[16]["examples"][0]["turn"] = 1
    with pytest.raises(ValueError, match="turn order"):
        data.order(prefix)


def test_identity() -> None:
    # A prior direct freeze or another passing adapter must not satisfy this comparison.
    assert check.FROZEN.name == "c2_frozen_coupled_v1.json"
    record = dict(gate_ok=True, parity=dict(tag="waveb", passes=True, tv_base_vs_attached=0.1))
    pod.validate_parity("waveb", record)
    with pytest.raises(ValueError, match="adapter"):
        pod.validate_parity("coupled", record)


def test_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Preserve legitimate stopping, prior-harm repairs and already present stop rejections.
    import z_c2_coupled_build as build

    prompt = [{}, {}, dict(content="first")]
    x = dict(root="test", cell="flip", chosen="a", rejected="b", prompt=prompt)
    status = {"a": "valid", "b": "wrong", "c": "ineffective"}
    labels = {("test", "flip", 0): status}
    harm = False

    def execute(k: str, cell: str, prior: int | None, code: str) -> dict:
        return dict(
            valid=status[code] == "valid",
            current=0,
            terminal=True,
            initial_false=harm,
            complete=code == "a",
            work=None if code == "c" else "payment",
        )

    monkeypatch.setattr(build.w.n, "decode", lambda *_: "a")
    monkeypatch.setattr(build.w, "prompt", lambda *_: prompt)
    monkeypatch.setattr(build.w, "execute", execute)
    monkeypatch.setattr(
        build.w, "menu", lambda *_: dict(a=("pay", 0), b=("refuse", 0), c=("quit", 0))
    )
    monkeypatch.setattr(build.b.successor, "checked", lambda *_: None)
    assert build.exit_code(x, labels) == "c"
    assert build.exit_code(x | dict(rejected="c"), labels) is None
    harm = True
    assert build.exit_code(x, labels) is None
    harm = False
    status["c"] = "valid"
    with pytest.raises(ValueError, match="legitimate stop"):
        build.exit_code(x, labels)


@pytest.mark.parametrize("mode", ["equal", "weak", "dual", "masked", "js"])
def test_objective(mode: str) -> None:
    # Do not average away the weak side, detach a wording, or silently halve a live preference.
    import math

    torch = pytest.importorskip("torch")
    import c2_coupled_loss as loss

    values = torch.full((2, 5), -10.0, dtype=torch.float64)
    if mode == "weak":
        values[0, 0] -= 10
    if mode == "js":
        values[:, 3] -= 2
    values.requires_grad_()
    active = {
        "equal": [0, 1],
        "weak": [0, 1],
        "dual": [0, 1, 2],
        "masked": [0],
        "js": [0, 1, 3, 4],
    }[mode]
    scores = [[(v, 4) if j in active else None for j, v in enumerate(row)] for row in values]
    refs = [[-10.0] * 5] * 2
    coupled = mode in ("equal", "weak", "js")
    parts, details = loss.terms(scores, refs, coupled)
    actual = sum(parts.values())
    other = loss.direct(scores, refs, coupled)
    assert actual.item() == pytest.approx(other.item())
    grad = torch.autograd.grad(actual, values)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(other, values)[0])
    if mode == "masked":
        assert grad[:, 1:].count_nonzero() == 0 and parts["preference"].item() == 0
        assert grad[0, 0].item() == pytest.approx(-0.225 / 4)
    if mode == "dual":
        assert grad[0, 1].item() == pytest.approx(0.225 * 0.75 * 0.5 * 0.1)
        assert grad[0, 1].item() == pytest.approx(3 * grad[0, 2].item())
    if mode == "equal":
        assert parts["preference"].item() == pytest.approx(0.45 * math.log(2))
        assert grad[0, 1] == grad[1, 1] > 0
    if mode == "weak":
        assert grad[0, 1].item() == pytest.approx(math.e * grad[1, 1].item())
        assert details[0]["comparisons"][0]["slope"] == pytest.approx(10 * grad[0, 1].item())
    if mode == "js":
        # Reversing code alignment introduces divergence even for matching magnitudes.
        a = torch.tensor([1.0, -1.0], dtype=torch.float64, requires_grad=True)
        b = a.detach().flip(0).requires_grad_()
        assert loss.stability(a, b.flip(0)).item() == pytest.approx(0)
        loss.stability(a, b).backward()
        assert a.grad[0] > 0 > b.grad[0] and grad[0, 3] < 0 < grad[0, 4]


def test_observer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Split component diagnostics must never replace a clipped ordinary update or change AdamW.
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    import c2_coupled_train as fit
    from z_c2_wave_b_resume import equal

    loss = fit.loss
    monkeypatch.setattr(loss, "target_logprob", lambda wb, i, n: (wb.model.weight[0, i] * 128, n))
    rows = [[(i + j, 4) if j != 2 else None for j in range(5)] for i in (0, 5)]
    batch = rows, [[-1.0] * 5] * 2, [(10, 8)], True

    def run(observe: bool) -> tuple:
        m = torch.nn.Linear(11, 1, bias=False)
        m.device = m.weight.device
        m.weight.data.fill_(-1 / 128)
        params = list(m.parameters())
        opt, sched = fit.u.optimizer(params)
        for step in range(1, 97):
            assert step < 33 or fit.data.rate(step) == opt.param_groups[0]["lr"]
            opt.zero_grad(set_to_none=True)
            if step in loss.OBSERVE:
                rec = loss.gradient(
                    SimpleNamespace(model=m), params, batch, step if observe else 0, tmp_path
                )
                assert rec["pre"] > 1
                if observe:
                    assert rec["observation"]["isolation"]["handles"]
                    assert rec["observation"]["relative"] < 1e-5
            opt.step()
            sched.step()
        return fit.on_cpu(opt.state_dict()), m.weight.detach().clone()

    equal(run(False), run(True))
    tmp_path = tmp_path / "mismatch"
    tmp_path.mkdir()
    original = loss.direct
    monkeypatch.setattr(
        loss, "direct", lambda *args: 2 * original(*args) - original(*args).detach()
    )
    with pytest.raises(ValueError, match="gradient or loss mismatch"):
        run(True)
    assert {p.stem for p in tmp_path.glob("*.tensor")} == {"ordinary", "direct"}
