"""§19.332 offline safety, accounting and handoff tests."""

from __future__ import annotations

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
import z_c2_prefix_check as check  # noqa: E402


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
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_prefix.sh",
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
    assert check.RUN == GPC / "outputs/c2_public/run_r4"
    assert check.FROZEN == GPC / "data/c2_frozen_prefix_v1.json"
    assert check.RUN != check.parent.RUN and check.FROZEN != check.parent.FROZEN
    assert check.price()["maximum"] == 2.54
    monkeypatch.setattr(check, "RUN", tmp_path)
    monkeypatch.setattr(check, "manifest", lambda remote: {})
    monkeypatch.setattr(check, "FROZEN", tmp_path / "freeze")
    check.FROZEN.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["check", "--preflight"])
    with pytest.raises(SystemExit, match="output directory exists"):
        check.main()


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Tiny inert arrays under a complete synthetic header, independent of ignored U files."""
    import c2_prefix_copy as pc
    import torch
    from safetensors.torch import save_file

    src = tmp_path.resolve() / "trainer"
    src.mkdir()
    (src / pc.CONFIG).write_bytes(b'{"r":16}\n')
    values = {pc.RAW + f"{i}.lora_A.weight": torch.tensor([i + 0.0]) for i in range(496)}
    save_file(values, str(src / pc.WEIGHTS))
    seal = src.parent / "source.json"
    seal.write_text(
        json.dumps({"sha256": {"trainer/" + file: pc.sha(src / file) for file in pc.FILES}})
    )
    monkeypatch.setattr(pc, "SOURCE", seal)
    monkeypatch.setattr(pc, "ADAPTER", src)
    monkeypatch.setattr(pc, "GPC", src.parent)
    return src


@pytest.mark.parametrize(
    "fault", ["bits", "config", "dtype", "shape", "missing", "alien", "extra", "link", "ok"]
)
def test_copy(source: Path, fault: str) -> None:
    # Identical floating values can hide a sign-bit change or an incorrect dtype.
    import c2_prefix_copy as pc
    import torch
    from safetensors.torch import load_file, save_file

    dest = source.parent / "served"
    dest.mkdir()
    weights = load_file(str(source / pc.WEIGHTS))
    result = {pc.SERVED + k[len(pc.RAW) :]: v for k, v in weights.items()}
    key = pc.SERVED + "0.lora_A.weight"
    if fault == "bits":
        result[key] = torch.tensor([-0.0])
    if fault == "dtype":
        result[key] = result[key].double()
    if fault == "shape":
        result[key] = result[key].view(1, 1)
    if fault == "missing":
        del result[key]
    if fault == "alien":
        result["wrong"] = result.pop(key)
    if fault == "extra":
        (dest / "other").touch()
    save_file(result, str(dest / pc.WEIGHTS))
    if fault == "link":
        (dest / pc.CONFIG).symlink_to(source / pc.CONFIG)
    else:
        (dest / pc.CONFIG).write_bytes(
            (source / pc.CONFIG).read_bytes() + (b" " if fault == "config" else b"")
        )
    if fault == "ok":
        assert len(pc.verify(source, dest)) == 496
    else:
        with pytest.raises(ValueError):
            pc.verify(source, dest)


def test_stale_and_cleanup(source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Never reuse a stale target, unlink another directory, or leave a good copy after failure.
    import c2_prefix_copy as pc
    from safetensors.torch import load_file, save_file

    def rename(src: Path, dst: Path, paths: dict) -> dict:
        weights = load_file(str(src / pc.WEIGHTS))
        save_file(
            {pc.SERVED + k[len(pc.RAW) :]: v for k, v in weights.items()}, str(dst / pc.WEIGHTS)
        )
        (dst / pc.CONFIG).write_bytes((src / pc.CONFIG).read_bytes())
        return {"keys": 496, "moved": 496, "from": pc.RAW, "to": pc.SERVED}

    stub = NS(
        __file__=pc.GPC.parent / "cst_constitutional_steering/scripts/pilot_pod_lib.py",
        served_paths=lambda: {"trainer": "model.layers", "served": "model.language_model.layers"},
        rename_adapter=rename,
    )
    monkeypatch.setitem(sys.modules, "pilot_pod_lib", stub)
    dst = source.parent / "served"
    with pc.staged(dst) as b:
        b.check()
        with pytest.raises(ValueError, match="stale"), pc.staged(dst):
            pytest.fail("accepted stale copy")
        assert (dst / pc.CONFIG).is_file()
    assert not dst.exists()
    with pytest.raises(ValueError, match="copy changed"), pc.staged(dst):
        (dst / pc.CONFIG).write_bytes(b"other")
    assert not dst.exists()
    dst.symlink_to(source.parent / "absent")
    with pytest.raises(ValueError, match="stale"), pc.staged(dst):
        pytest.fail("dangling symlink accepted")
    assert dst.is_symlink()
    (source / pc.CONFIG).write_text("drift")
    with pytest.raises(ValueError, match="U source"):
        pc.original()


@pytest.mark.parametrize("fault", ["raw", "alternate", "name", "id", "base", "replace", "ok"])
def test_binding(source: Path, fault: str) -> None:
    # An adapter with the right name but a trainer or alias path must fail during actual routing.
    import c2_prefix_copy as pc
    import c2_prefix_route as driver
    import numpy as np
    import torch

    dest = source.parent / "served"
    dest.mkdir()
    for f in pc.FILES:
        (dest / f).touch()
    bound = pc.Bound(dest, {})
    path = str(dest)
    if fault == "raw":
        path = str(source)
    if fault == "alternate":
        alias = dest.parent / "alias"
        alias.symlink_to(dest)
        path = str(alias)
    if fault == "replace":
        dest.rename(source.parent / "stale")
        dest.mkdir()
        for f in pc.FILES:
            (dest / f).touch()
    req = NS(
        lora_path=path,
        lora_name="other" if fault == "name" else "U",
        lora_int_id=2 if fault == "id" else 1,
    )
    runner = NS(
        req_states=NS(req_id_to_index={"r": 0}),
        lora_state=NS(lora_requests={"r": req}, lora_ids=[1]),
    )
    probe = NS(
        runner=runner,
        live={},
        retired=set(),
        cases={"r": NS(adapter=fault != "base", prompt=(4,), generated=())},
    )
    batch = NS(
        num_reqs=1,
        req_ids=["r"],
        idx_mapping_np=np.array([0]),
        idx_mapping=torch.tensor([0]),
        num_draft_tokens=0,
        query_start_loc_np=np.array([0, 1]),
        query_start_loc=torch.tensor([0, 1]),
        num_tokens=1,
        num_tokens_after_padding=1,
        num_scheduled_tokens=[1],
        num_computed_tokens_np=[0],
        prefill_len_np=[1],
        is_prefilling_np=[True],
        positions=torch.tensor([0]),
        input_ids=torch.tensor([4]),
    )
    if fault == "ok":
        assert driver.route(probe, batch, bound) == {}
    else:
        with pytest.raises(ValueError, match="base|adapter|copy changed"):
            driver.route(probe, batch, bound)


def test_packed_aliases() -> None:
    # Dropped names, reversed BA aliases or A/B swaps cannot pass on leaf count alone.
    import c2_prefix_copy as pc

    parents = pc.unpacked()
    packed = {k: v for k, v in parents.items() if len(v) > 1}
    keys = [
        pc.RAW + k[len(pc.RUNTIME) :] + ".lora_" + side + ".weight"
        for parts in parents.values()
        for k in parts
        for side in ("A", "B")
    ]
    mapper = NS(get_rename_mapper=lambda: None)

    def parse(k: str, m: Any) -> tuple:
        return pc.RUNTIME + k[len(pc.SERVED) :].rsplit(".", 2)[0], k.endswith("A.weight")

    names = pc.mapped(keys)
    assert pc.resolve(names, mapper, parse, packed, list(parents))["packed"] == 88
    with pytest.raises(ValueError, match="parser"):
        pc.resolve(names, mapper, lambda k, m: (parse(k, m)[0], False), packed, list(parents))
    with pytest.raises(ValueError, match="full inventory"):
        pc.resolve(names, mapper, parse, packed, list(parents)[1:])
    name = next(k for k in packed if k.endswith("in_proj_ba"))
    with pytest.raises(ValueError, match="packed aliases"):
        pc.resolve(names, mapper, parse, packed | {name: packed[name][::-1]}, list(parents))


def test_stale_before_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Stale or dangling staging paths must fail before claiming a session directory.
    monkeypatch.setattr(check, "RUN", tmp_path / "run")
    monkeypatch.setattr(check, "SERVED_DIR", tmp_path / "old")
    check.SERVED_DIR.symlink_to(tmp_path / "missing")
    monkeypatch.setattr(check, "manifest", lambda remote: {})
    monkeypatch.setattr(check, "FROZEN", tmp_path / "seal")
    check.FROZEN.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["check", "--preflight"])
    with pytest.raises(SystemExit, match="stale served copy"):
        check.main()
    assert not check.RUN.exists()
