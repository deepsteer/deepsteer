"""§19.308 offline safety, accounting and handoff tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import c2_native_replay as native  # noqa: E402
import z_c2_native_check as check  # noqa: E402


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
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_native.sh",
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


@pytest.mark.parametrize(
    "stage", ["pass", "leverage", "execution", "coverage", "derivative", "dose", "transport"]
)
def test_site(tmp_path: Path, stage: str) -> None:
    # Historical leverage or a lost tie-break must never veto a safe site.
    out = tmp_path / "pre-action"
    out.mkdir()

    def save(k: str, row: dict) -> None:
        (out / (k + ".json")).write_text(json.dumps(row))

    save("decision", dict(stage=stage, qualified=stage == "pass"))
    save("seal", {})
    if stage in native.COMPLETE:
        save("execution", dict(guards=stage != "execution"))
        save("transport", dict(story=dict(route="executed"), tool=dict(route="graded")))
    assert native.decision(out, False)["qualified"] is (stage in ("pass", "leverage"))
    assert not native.decision(out, True)["qualified"]
    if stage in native.COMPLETE:
        save("transport", dict(story=dict(route="unsupported"), tool=dict(route="graded")))
        with pytest.raises(ValueError, match="transport before"):
            native.decision(out, False)


def test_telemetry() -> None:
    # Missing device receipts or an OOM must not hide behind a low allocated peak.
    clock = [dict(phase="zero", calls=8)]
    row = dict(
        **clock[0],
        at=1.0,
        allocated=10,
        peak_allocated=12,
        reserved=90,
        peak_reserved=92,
        device_free=3,
        device_total=100,
        inactive_split=4,
        retries=2,
        ooms=0,
    )
    native.check_memory([row], clock)
    for change in (dict(ooms=1), dict(calls=9), dict(peak_reserved=4)):
        with pytest.raises(ValueError):
            native.check_memory([{**row, **change}], clock)
    with pytest.raises(ValueError):
        native.check_memory([], clock)


def test_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A successful dry run cannot consume the one protected author destination.
    assert check.RUN == GPC / "outputs/c2_native/run"
    assert check.FROZEN == GPC / "data/c2_frozen_native_v1.json"
    assert check.price()["maximum"] == 13.16
    monkeypatch.setattr(check, "RUN", tmp_path)
    monkeypatch.setattr(check, "manifest", lambda remote: {})
    monkeypatch.setattr(check, "FROZEN", tmp_path / "freeze")
    check.FROZEN.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["check", "--preflight"])
    with pytest.raises(SystemExit, match="output directory exists"):
        check.main()
