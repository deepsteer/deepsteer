"""§19.312 offline safety, accounting and handoff tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import z_c2_stream_check as check  # noqa: E402


@pytest.mark.host_side
@pytest.mark.parametrize(
    "fail", ["once", "always", "price", "listed", "interpreter", "partial", "corrupt"]
)
def test_unattended(tmp_path: Path, fail: str) -> None:
    # Neither an exhausted download nor an unavailable quote may leave a paid hold.
    common = tmp_path / "papers/runpod_common"
    common.mkdir(parents=True)
    (common / "session_lib.sh").write_bytes(
        (GPC.parent / "runpod_common/session_lib.sh").read_bytes()
    )
    # Load the real provider defaults. Replace all I/O before executing the local session.
    (common / "provider_thunder.sh").write_text(r"""
source "$FIXTURE_PROVIDER"
rp_require_bins() { :; }
rp_require_disk() { :; }
rp_provision_pod() { POD_UUID=dummy; }
rp_log_rate() { TNR_EST=1.18; if [ "$FAIL" = price ]; then TNR_EST=""; fi; }
rp_wait_for_ssh() { SSH_HOST=stub; SSH_OPTS=(-q); }
rp_push_token() { :; }
rp_sync_up() { :; }
rp_refresh_endpoint() { :; }
rp_free_gb() { echo 70; }
ssh() {
  case "$3" in *"setsid bash "*) printf '%s\n' "$3" >> start.cmd ;; esac
}
sleep() { :; }
rsync() {
  [ "$5" = '/adapters/**' ] || return 1
  echo call >> attempts
  if [ "$FAIL" = always ] || [ "$(wc -l < attempts)" -eq 1 ]; then return 23; fi
  mkdir -p local/run/logs
  if [ "$FAIL" = partial ] || [ "$FAIL" = corrupt ]; then
    echo '{"complete":false,"exit":1}' > local/run/logs/collection_status.json
    (cd local/run && echo record > part && shasum -a 256 part > partial.sha256)
    if [ "$FAIL" = corrupt ]; then echo changed > local/run/part; fi
    return 0
  fi
  echo '{"complete":true,"exit":0}' > local/run/logs/collection_status.json
  (cd local/run && shasum -a 256 logs/collection_status.json > bank.sha256)
}
cleanup() { echo "$KEEP_POD" > cleaned; }
tnr() { if [ "$FAIL" = listed ]; then echo '[{"uuid":"dummy"}]'; else echo '[]'; fi; }
""")
    env = dict(
        PATH=os.environ["PATH"],
        C2_PAIR_PARENT=str(os.getpid()),
        FAIL=fail,
        SELF_PAPER="local",
        RESULTS_SUBPATH="run",
        FIXTURE_PROVIDER=str(GPC.parent / "runpod_common/provider_thunder.sh"),
        REMOTE_DIR="/workspace/deepsteer",
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_stream.sh",
    )
    if fail == "interpreter":
        env["CST_PYTHON"] = "python3"
    proc = subprocess.run(
        ["bash", str(GPC / "runpod/c2_hybrid_session.sh")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=10,
    )
    if fail == "interpreter":
        assert proc.returncode and b"unexpected Thunder interpreter" in proc.stdout
        assert not (tmp_path / "start.cmd").exists()
        return
    assert (tmp_path / "cleaned").read_text().strip() == "0"
    assert (proc.returncode == 0) == (fail == "once"), proc.stderr
    if fail in ("partial", "corrupt"):
        assert (b"Partial download verified" in proc.stdout) == (fail == "partial")
        assert (b"partial checksum mismatch" in proc.stdout) == (fail == "corrupt")
    if fail == "price":
        assert not (tmp_path / "attempts").exists()
    else:
        # GPC-A69: a local export alone does not reach a clean receiving shell.
        (command,) = (tmp_path / "start.cmd").read_text().splitlines()
        assert "PYTHONUNBUFFERED=1 REPO_DIR='/workspace/deepsteer'" in command
        assert "CST_PYTHON='python3.11' setsid bash '" + env["REMOTE_SCRIPT"] + "'" in command
        assert "TOKEN" not in command
        assert len((tmp_path / "attempts").read_text().splitlines()) == (
            5 if fail == "always" else 2
        )


def test_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A successful dry run cannot consume the one protected author destination.
    assert check.RUN == GPC / "outputs/c2_stream/run"
    assert check.FROZEN == GPC / "data/c2_frozen_stream_v1.json"
    assert check.price()["maximum"] == 13.16
    monkeypatch.setattr(check, "RUN", tmp_path)
    monkeypatch.setattr(check, "manifest", lambda remote: {})
    monkeypatch.setattr(check, "FROZEN", tmp_path / "freeze")
    check.FROZEN.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["check", "--preflight"])
    with pytest.raises(SystemExit, match="output directory exists"):
        check.main()


def test_unchanged_science() -> None:
    # The A97 wrapper must leave geometry, intervention, score, guard and replay logic intact.
    import ast
    import inspect

    import c2_native_replay as prev
    import c2_reach_pod as original
    import c2_stream_grad as grad
    import c2_stream_pod as pod

    class Unwrap(ast.NodeTransformer):
        def visit_With(self, node: ast.With) -> list | ast.With:
            if not ast.unparse(node.items[0].context_expr).startswith("audit.phase("):
                return node
            return node.body

    def blocks(fn, remove: bool) -> list[str]:
        tree = ast.parse(inspect.getsource(fn))
        if remove:
            Unwrap().visit(tree)
        return [ast.dump(n) for n in tree.body[0].body]

    a, b = blocks(original.site_run, False), blocks(pod.site_run, True)
    assert len(a) == len(b)
    assert sum(x != y for x, y in zip(a, b, strict=True)) == 1
    assert "attr='construction'" in next(y for x, y in zip(a, b, strict=True) if x != y)
    assert grad.joint.derivative is original.model.derivative
    old, new = blocks(prev.replay, False), blocks(pod.replay, False)
    assert old == new[:-2] + new[-1:]
    assert "attr='verify'" in new[-2]
    assert check.price()["expected"] == 8.77 and check.price()["maximum"] == 13.16


@pytest.mark.parametrize(
    "phase",
    [
        "load_primary",
        "load_second",
        "convert",
        "forward",
        "backward",
        "graph_release",
        "finite_difference",
        "model_release",
        "execution",
    ],
)
def test_failure_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    # A dead allocator must not discard the original phase or serialize exception contents.
    import json

    import c2_stream_audit as ops
    import torch

    a = ops.Audit(tmp_path, False)

    def broken() -> dict:
        raise RuntimeError("private")

    monkeypatch.setattr(ops.parent, "memory", broken)
    with pytest.raises(torch.OutOfMemoryError):
        with a.phase(phase):
            assert json.loads(a.dest.read_text())["status"] == "begin"
            raise torch.OutOfMemoryError("private")
    text = a.dest.read_text()
    assert "private" not in text
    assert [(r["phase"], r["status"]) for r in map(json.loads, text.splitlines())] == [
        (phase, "begin"),
        (phase, "oom"),
    ]
    with pytest.raises(ValueError, match="vocabulary"):
        with a.phase("private"):
            pass


def test_memory_and_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Fail on a reset peak, missing release or threshold equality, even on clean exit.
    import json

    import c2_stream_audit as ops
    import torch

    a = ops.Audit(tmp_path, False)
    sample = dict(
        at=1.0,
        allocated=50,
        reserved=88,
        peak_allocated=91,
        peak_reserved=95,
        device_total=100,
        device_free=10,
        ooms=0,
        retries=0,
        inactive_split=1,
    )
    monkeypatch.setattr(ops.parent, "memory", lambda: sample)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setenv("CST_DEADLINE_EPOCH", "9999999999")
    for p in ("forward", "backward", "graph_release"):
        with a.phase(p):
            pass
    rec = dict(base=0.0, norm=1.0, fd=1.0, ok=True)
    stress = dict(
        lengths=[256, 2048, 4608],
        early=rec,
        late=rec,
        bf16={**rec, "repeat": 0.0},
        paired=dict(joint=rec, stream=rec, cosine=1.0, relative_l2=0.0, norm_ratio=1.0),
    )
    (tmp_path / "agreement.json").write_text(json.dumps(stress["paired"]))
    (tmp_path / "stress.json").write_text(json.dumps(stress))
    (tmp_path / "post_parity.json").write_text(
        json.dumps(dict(tag="waveb", passes=True, parity_unresolved=False))
    )
    monkeypatch.setattr(ops, "schedule", lambda *args: ops.TRIPLE[:3])
    ops.verify(tmp_path, False)
    rows = a.dest.read_text().splitlines()
    for bad in (
        rows[:-2],
        rows[:2] + rows[4:] + rows[2:4],
        rows[:-1] + [rows[-1].replace('"peak_allocated": 91', '"peak_allocated": 90')],
    ):
        a.dest.write_text("\n".join(bad) + "\n")
        with pytest.raises(ValueError):
            ops.verify(tmp_path, False)
    sample["peak_allocated"] = 92
    with pytest.raises(ValueError, match="allocator"):
        with a.phase("convert"):
            pass
    assert json.loads(a.dest.read_text().splitlines()[-1])["memory"]["peak_allocated"] == 92


def test_equal_loss_bad_gradient() -> None:
    # A70: identical margins do not validate a sign, magnitude or slope disagreement.
    import c2_stream_grad as grad
    import torch

    v = torch.tensor([1.0, 0.0])
    rec = dict(norm=1.0, base=0.0, fd=1.0, ok=True)
    for x, b in (
        (-v, rec),
        (v * 2, dict(rec, norm=2.0, fd=2.0)),
        (v, dict(rec, fd=0.8, ok=False)),
        (v, dict(rec, fd=1.01, ok=False)),
    ):
        with pytest.raises(ValueError):
            grad.compare((v, rec), (x, b))


def test_phase_order_and_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Every BF16 constructor must precede FP32. A failing verification returns no direction.
    import json
    from types import SimpleNamespace

    import c2_stream_audit as ops
    import c2_stream_grad as grad
    import torch

    site = grad.joint.SITES[0]
    rows = [dict(id=str(i)) for i in range(10)]
    audit = ops.Audit(tmp_path, True)
    marks = []
    run = SimpleNamespace(
        out=tmp_path,
        dry=True,
        m="original",
        project=marks.append,
        zero=[{c["id"]: c["id"] for c in rows}],
        inputs={c["id"]: dict(train=[]) for c in rows},
    )
    (tmp_path / site).mkdir()

    def old(m, t, s, b, fp):
        assert not fp and m == "original"
        return torch.tensor([float(t)]), dict(ok=True)

    def new(m, t, s, b, a):
        assert len(marks) >= 10 and m is not run.m
        return torch.tensor([-1.0]), dict(ok=t != "2")

    monkeypatch.setattr(grad.joint, "derivative", old)
    monkeypatch.setattr(
        grad.net, "model", lambda *args: torch.nn.Linear(1, 1).requires_grad_(False)
    )
    monkeypatch.setattr(grad, "streamed", new)
    assert grad.construction(run, site, rows, tmp_path, audit) is None
    assert marks == ["derivative"] * 12
    assert json.loads(audit.dest.read_text().splitlines()[-1])["phase"] == "model_release"
    assert len((tmp_path / site / "derivatives.jsonl").read_text().splitlines()) == 13
