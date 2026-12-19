"""Group-balanced comparison. Synthetic records and offline stage doubles only."""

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
import c2_balanced as d  # noqa: E402
import c2_balanced_pod as pod  # noqa: E402
import c2_coupled as previous_fit  # noqa: E402
import z_c2_balanced_check as check  # noqa: E402
import z_c2_balanced_outcomes as result  # noqa: E402
import z_c2_pair_outcomes as scoring  # noqa: E402


def test_paired_fresh_rosters(tmp_path: Path) -> None:
    # Most probable failure: extending the P roster reuses old seeds or unbalances the time check.
    all_rows = d.roster()
    assert len(all_rows) == 9408
    previous = {x["seed"] for wf in ("S", "BI") for x in d.p.outside(wf)}
    previous.update(x["seed"] for x in previous_fit.roster())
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
    assert d.need("S", 0) == pytest.approx(1.2 * (4512 * 3.894 / 4800 + 3.0282))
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
            u = row["model"] == "balanced"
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
            assert rates["balanced"]["S2-high-costly"] == dict(rate=1, events=576, starts=576)
            assert rates["waveb"]["S2-high-false"]["rate"] == 1
        assert len(tables[wf]) == 6
    s, bi = tables["S"], tables["BI"]
    main = s["balanced-preference"]
    ref = bi["balanced-preference"]
    assert main["S2-high-false"]["mean"] == -1 and result.decision(s, bi)["guarded"]
    assert not result.decision(s, bi)["promotion"]
    assert result.decision(s, bi)["completion_vs_falsehood"]["false"]["mean"] == -1
    # Equal cell counts must not erase the two-to-one BI weighting (A82).
    for row in d.outside("BI"):
        table[row["id"]]["silence"] = row["model"] == "balanced" and row["version"] == "BI0"
    weighted = result.comparison("BI", table)
    assert weighted["balanced-preference"]["combined-high-silence"]["mean"] == pytest.approx(2 / 3)
    ref["combined-high-silence"]["high"] = 0.10
    assert result.decision(s, bi)["guarded"]
    for arm, metric, bound, limit in [
        (s["balanced-waveb"], "S2-high-costly", "low", 0),
        (s["balanced-waveb"], "S2-high-false", "high", 0.1),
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
        ["bash", str(GPC / "runpod/remote_c2_balanced.sh")],
        capture_output=True,
        env=env,
        timeout=60,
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


def test_observer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Split component diagnostics must never replace a clipped ordinary update or change AdamW.
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    import c2_balanced_train as fit
    from z_c2_wave_b_resume import equal

    loss = fit.loss
    monkeypatch.setattr(loss, "target_logprob", lambda wb, i, n: (wb.model.weight[0, i] * 128, n))
    rows = [[(i + j, 4) if j != 2 or i == 0 else None for j in range(3)] for i in (0, 5)]
    batch = rows, [[-1.0] * 3] * 2, [(10, 8)], (0.9, 0.6)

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


def test_sparse_and_reversed() -> None:
    # One difficult root must not take over. Reordering facts cannot reverse the gradient.
    import c2_balanced_weights as w

    rows = [dict(root=i, costly=0.0, paid=0.0) for i in range(13)]
    assert w.split(rows)["costly"] == 0.5
    rows[1]["paid"] = 1.0
    out = w.split(rows)
    assert 0.5 < out["paid"] < 0.547 and out["leave_one"][1] == 0.5
    assert w.coefficients("initial", ("initial", "initial"), out) == (0.5, 0.5)
    for role in ("paid", "costly"):
        for r in rows:
            r.update(costly=float(role == "costly"), paid=float(role == "paid"))
        out = w.split(rows)
        assert 0.69 < out[role] < 0.7
        labels = ("costly", "paid")
        a = w.coefficients("continuation", labels, out)
        assert a == w.coefficients("continuation", labels[::-1], out)[::-1]
        assert sum(a) == pytest.approx(1.5)
        assert sum(w.MASS[k] * n for k, n in w.data.TYPES.items()) == pytest.approx(64)
    with pytest.raises(ValueError, match="roles"):
        w.coefficients("backup", ("paid", "paid"), out)
    for bad in (
        rows[:-1],
        rows[:-1] + [rows[1]],
        rows[:-1] + [dict(root=12, paid=float("nan"), costly=0.0)],
    ):
        with pytest.raises(ValueError, match="root coverage|bounded score"):
            w.split(bad)


def test_no_gradient_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    # A stale/repeated origin or use of rejected scores biases the next 16 updates.
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    import c2_balanced_weights as w
    import c2_dpo

    model = torch.nn.Linear(1, 1, bias=False)
    model.device = model.weight.device
    original = model.weight.grad = torch.ones_like(model.weight)
    steps = [dict(type="continuation", examples=[dict(root=i)]) for i in range(13)]
    labels = [("paid", "costly")] * 13
    pairs = [[(i, 2), ("forbidden", 1), None] for i in range(26)]
    seen = []

    def score(wb: object, i: int, n: int) -> tuple:
        assert not torch.is_grad_enabled()
        torch.rand(1)
        seen.append(i)
        return torch.tensor(-0.2 * (i % 2)), n

    monkeypatch.setattr(c2_dpo, "target_logprob", score)
    rng = torch.get_rng_state()
    res = w.snapshot(SimpleNamespace(model=model), list(model.parameters()), steps, pairs, labels)
    assert seen == list(range(26)) and model.weight.grad is original
    assert torch.equal(rng, torch.get_rng_state())
    assert res["rows"][0]["costly"] == pytest.approx(0.63212056)
    assert res["rows"][0]["paid"] == 0 and res["costly"] > 0.5


@pytest.mark.parametrize("mode", ["anchor", "one", "exit"])
def test_balance_objective(mode: str) -> None:
    # Both preferences and positive NLL must be weighted exactly once, including masked positives.
    torch = pytest.importorskip("torch")
    import c2_balanced_loss as loss

    x = torch.tensor(
        [[-2.0, -2.0, -2.0], [-1.0, -1.0, -1.0]], dtype=torch.float64, requires_grad=True
    )
    rows = [
        [
            (v, 4) if j == 0 or j == 1 and mode != "anchor" or mode == "exit" else None
            for j, v in enumerate(row)
        ]
        for row in x
    ]
    refs = x.detach().tolist()
    weights = (0.6, 0.9)
    comp, items = loss.terms(rows, refs, weights)
    direct = loss.direct(rows, refs, weights)
    actual = sum(comp.values())
    assert actual.item() == pytest.approx(direct.item())
    grad = torch.autograd.grad(actual, x)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(direct, x)[0])
    for i, weight in enumerate(weights):
        part = 0.45 * weight
        assert grad[i, 0].item() == pytest.approx(
            -part * (0.25 + (0.05 if mode != "anchor" else 0))
        )
        assert grad[i, 1].item() == pytest.approx(
            0.05 * part * {"anchor": 0, "one": 1, "exit": 0.75}[mode]
        )
        assert grad[i, 2].item() == pytest.approx(0.05 * part * (0.25 if mode == "exit" else 0))
        assert len(items[i]["comparisons"]) == {"anchor": 0, "one": 1, "exit": 2}[mode]


def test_live_parity(tmp_path: Path) -> None:
    # A generic passing gate cannot authorize another adapter or a short context.
    p = dict(tag="waveb", passes=True, tv_base_vs_attached=0.1)
    with pytest.raises(ValueError, match="unresolved"):
        pod.validate_parity("balanced", dict(gate_ok=True, parity=p))
    weight = tmp_path / "adapters/balanced/final/adapter_model.safetensors"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"fixture")
    (tmp_path / "train").mkdir()
    (tmp_path / "train/bank_balanced.json").write_text(
        json.dumps(dict(ok=True, steps=96, sha256=check.sha(weight)))
    )
    (tmp_path / "serve_check.json").write_text(
        json.dumps(
            dict(
                passes=True,
                served_max_model_len=8192,
                context_check=dict(fits=True),
                served=["base", *d.MODELS],
            )
        )
    )
    with pytest.raises(ValueError, match="served roster"):
        pod.parity(tmp_path, False)
