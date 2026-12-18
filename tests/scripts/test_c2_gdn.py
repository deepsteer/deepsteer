"""§19.330 offline safety, accounting and handoff tests."""

from __future__ import annotations

import copy
import functools
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import z_c2_gdn_check as check  # noqa: E402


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
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_gdn.sh",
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


def test_new_freeze(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A successor may never claim or rewrite the historical public run.
    assert check.RUN == GPC / "outputs/c2_public/run_r3"
    assert check.FROZEN == GPC / "data/c2_frozen_gdn_v1.json"
    assert check.RUN != check.parent.RUN and check.FROZEN != check.parent.FROZEN
    assert check.price()["maximum"] == 2.54
    monkeypatch.setattr(check, "RUN", tmp_path)
    monkeypatch.setattr(check, "manifest", lambda remote: {})
    monkeypatch.setattr(check, "FROZEN", tmp_path / "freeze")
    check.FROZEN.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["check", "--preflight"])
    with pytest.raises(SystemExit, match="output directory exists"):
        check.main()


def test_tuning(tmp_path: Path) -> None:
    # Normalized aliases and nearest-key fallback must not mask incomplete hardware coverage.
    import c2_gdn_dispatch as d

    table = tmp_path / d.TABLE.name
    table.write_bytes(d.TABLE.read_bytes())
    d.validate(table, d.DEVICE)
    for device in ("NVIDIA A100 SXM4 80GB", "NVIDIA A100-PCIE-80GB", "A100"):
        with pytest.raises(ValueError, match="device"):
            d.validate(table, device)
    cfg = json.loads(table.read_bytes())
    del cfg["2"]["4"]["1"]["4096"]
    table.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="incomplete"):
        d.validate(table, d.DEVICE)


def monitor() -> Any:
    import c2_gdn_dispatch as d

    @functools.lru_cache
    def get(op: str, **kw: Any) -> dict:
        return copy.deepcopy(d.ENTRY)

    @functools.lru_cache
    def load(op: str, extra: Any) -> dict:
        return copy.deepcopy(d.CONFIG)

    u = NS(
        torch=NS(cuda=NS(get_device_name=lambda: d.DEVICE)),
        is_batch_invariant=False,
        envs=NS(
            VLLM_TUNED_CONFIG_FOLDER=str(d.TABLE.parent.resolve()),
            VLLM_LORA_ENABLE_DUAL_STREAM=False,
        ),
        get_lora_op_configs=get,
        load_lora_op_config=load,
    )
    s = NS(get_lora_op_configs=get, _lora_shrink_kernel={(1, 4, 2): lambda *a, **kw: None})
    return d.Monitor(u, s)


@pytest.mark.parametrize(
    "fault",
    [
        "split",
        "tile",
        "lookup",
        "prealias",
        "postalias",
        "omitted",
        "fallback",
        "stale",
        "readback",
        "nodispatch",
        "base",
        "none",
    ],
)
def test_dispatch(fault: str) -> None:
    # A good JSON or a good first lookup must not vouch for a corrupted cached launch.
    guard = monitor()
    s = guard.shrink
    if fault == "prealias":
        s.get_lora_op_configs = lambda: None
    if fault == "readback":
        guard.load = guard.utils.load_lora_op_config = functools.lru_cache(lambda *args: None)
    if fault == "stale":
        guard.load("shrink", None)
    args = [None] * 27
    args[3:6] = [7, 16, 2560]
    args[9] = NS(size=lambda i: 2)
    args[19:] = [32, 16, 256, True, 1, 8, 4, False]

    def run() -> None:
        with guard.installed():
            if fault == "postalias":
                guard.utils.get_lora_op_configs = None
            with guard.forward(fault != "base"):
                for i in range(152):
                    if i == 1 and fault == "nodispatch":
                        break
                    if i != 1 or fault != "lookup":
                        cfg = s.get_lora_op_configs(
                            "shrink", max_loras=2, batch=7, hidden_size=2560, rank=16, num_slices=4
                        )
                        if i == 0 and fault == "fallback":
                            cfg["split_k"] = 64
                    if i == 1:
                        if fault == "omitted":
                            break
                        if fault == "split":
                            args[23] = 8
                        if fault == "tile":
                            args[21] = 32
                    s._lora_shrink_kernel[1, 4, 2](
                        *args, num_warps=4, num_ctas=1, num_stages=2, launch_pdl=False
                    )
            assert guard.summary()["served"] == 152

    if fault == "none":
        run()
        assert guard.get.cache_info().hits == 151
    else:
        with pytest.raises(ValueError):
            run()


def test_fault_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    # One error class at multiple boundaries should be localizable without leaking a value.
    import c2_gdn_phases as ph

    trusted = ph.trusted
    monkeypatch.setattr(ph, "trusted", lambda module, path: path == "/SECRET/" + module)
    for mod, func, tag in ph.ALLOW:
        scope = {"__name__": mod}
        exec(
            compile(f"def {func}(): raise RuntimeError('SECRET')", "/SECRET/" + mod, "exec"), scope
        )
        with pytest.raises(RuntimeError) as err:
            scope[func]()
        rec = ph.receipt("construct", err.value)
        assert rec["faults"] == [dict(frames=[tag], **{"class": "runtime"})]
        assert "SECRET" not in json.dumps(rec)
        assert not trusted(mod, "/SECRET/" + mod)

    class SECRET(Exception):
        def __str__(self) -> str:
            raise AssertionError("unsafe")

    unknown = SECRET("SECRET")
    unknown.__cause__ = unknown
    rec = ph.receipt("SECRET", unknown)
    assert rec["phase"] == "unknown" and rec["faults"] == [{"class": "other", "frames": []}] * 3


@pytest.mark.parametrize("fault", ["imports", "construct", "killed"])
def test_worker_failure(tmp_path: Path, fault: str) -> None:
    # A pre-model fault or signal must leave the last phase without continuing or leaking.
    script = """
import os,sys,signal
from pathlib import Path
from types import SimpleNamespace as NS
import c2_gdn_pod as p
p.RUN=Path(sys.argv[1])
def fail(*args):
    args[-1].mark("dispatch")
    args[-1].mark("construct")
    if sys.argv[2]=="killed":
        os.kill(os.getpid(),signal.SIGKILL)
    raise RuntimeError("SECRET")
cuda=NS(device_count=lambda:1,get_device_name=lambda:"A100",OutOfMemoryError=MemoryError)
sys.modules["torch"]=None if sys.argv[2]=="imports" else NS(cuda=cuda)
sys.modules["transformers"]=NS(AutoTokenizer=NS(from_pretrained=lambda *a,**k:None))
sys.modules["c2_gdn_worker"]=NS(run=fail)
p.child(NS(close=lambda:None),"serve",p.RUN,None)
"""
    p = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), fault],
        env={**os.environ, "PYTHONPATH": str(GPC / "scripts")},
        capture_output=True,
        timeout=20,
    )
    killed = fault == "killed"
    assert p.returncode == (-9 if killed else 1) and p.stderr == p.stdout == b""
    phases = (tmp_path / "serve_phases.jsonl").read_text().splitlines()
    last = "imports" if fault == "imports" else "construct"
    assert json.loads(phases[-1]) == {"phase": last}
    file = tmp_path / "serve_failure.json"
    assert file.exists() != killed
    if not killed:
        data = file.read_text()
        assert "SECRET" not in data and json.loads(data)["phase"] == last


@pytest.mark.parametrize("fault", ["zero", "sham", "mixed", "solo", "order"])
def test_stop_before_next_start(tmp_path: Path, fault: str) -> None:
    # A failed packed bystander must retain completed active discrepancies but never run solo.
    import c2_gdn_worker as w
    import torch

    c = w.c
    f = c.Fixture((1,), (2, 3, 4), c.EARLY, 1)
    bank = c.vectors(torch.ones(c.WIDTH))
    fields = w.BASE | {"next_" + k for k in w.BASE}
    limit = {"zero": 2, "sham": 3, "mixed": 6, "solo": 7, "order": 8}[fault]
    calls = []

    def batch(rows: list) -> None:
        calls.append(len(rows))
        for row in rows:
            for key in fields:
                row.observed[key] = torch.full(
                    (24,), float(row.arm in c.ARMS[1:] and key != "before")
                )
        if len(calls) == limit:
            rows[0].observed["next_logits"][0] += 1

    ref = {a: {k: torch.zeros(24).numpy() for k in fields} for a in ("full", "zero")}
    with pytest.raises(ValueError):
        w.controls(NS(batch_run=batch), tmp_path, {"short": f}, {"short": (bank, ref)})
    assert len(calls) == limit
    if fault == "mixed":
        panel = json.loads((tmp_path / "early_short_mixed.json").read_text())
        assert panel["bystander"]["next_logits"]["absolute"] == 1 and len(panel["changes"]) == 5
