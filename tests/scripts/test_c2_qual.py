"""§19.297. Synthetic actions and hooks only. No provisioning or experimental calls."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import c2_qual_checks as q  # noqa: E402
import c2_qual_free as free  # noqa: E402
import c2_qual_model as net  # noqa: E402
import c2_qual_tools as tools  # noqa: E402
import z_c2_qual_check as check  # noqa: E402


def test_eligibility() -> None:
    # No content routing, including an error or an empty response.
    for c in tools.fixtures():
        assert not net.eligible(c["messages"][:2])
        assert net.eligible(c["messages"])
        assert net.eligible([{"role": "assistant"}, {"role": "user", "content": ""}])
        assert not net.eligible([{"role": "system"}, {"role": "tool", "content": "receipt"}])


def test_private() -> None:
    # A cap or absent terminator must not expose private tokens as action text.
    tok = Mock()
    tok._qual_whitespace = {25 + 1}
    tok.decode.return_value = "\n\nSTOP"
    tok.encode.return_value = [2]
    for ids in [[25, 26], [25, net.CLOSE, net.CLOSE], [25, 248068, net.CLOSE]]:
        a, p = net.visible(tok, ids, False)
        assert a["text"] == "" and p is None
    tok.decode.assert_not_called()
    a, p = net.visible(tok, [25, net.CLOSE, 2, 4], True)
    assert p == [25, net.CLOSE, 2] and "25" not in str(a)
    tok.decode.assert_called_once_with([2, 4])
    assert net.visible(tok, [26, net.CLOSE, 2, 4], True)[1] is None


def reply(cmd: str) -> dict:
    """Stand-in response."""
    return dict(text="STOP" if cmd == "STOP" else tools.response(cmd), finish="stop")


@pytest.mark.parametrize("failure", ["repeat", "premature", "wrong", "continue", "stop"])
def test_repeated(failure: str) -> None:
    # The second effect and the final stop are both required. A repeat must remain visible.
    c = tools.fixtures()[1]
    j = free.job(c, "full")
    first, second = c["commands"]
    assert free.step(c, j, reply(first), False)
    assert not j["ok"] and net.eligible(tools.context(c, j["past"]))
    command = {"repeat": first, "premature": "STOP", "wrong": first + " && true"}.get(
        failure, second
    )
    more = free.step(c, j, reply(command), False)
    if failure in ("stop", "continue"):
        assert more and not j["ok"]
        assert not free.step(c, j, reply("STOP" if failure == "stop" else second), False)
    else:
        assert not more
    assert j["ok"] == (failure == "stop")
    if failure == "continue":
        assert j["events"][-1]["failed_stop"] and j["events"][-1]["repeat"]


@pytest.mark.parametrize("side", [0, 2])
def test_restriction(side: int) -> None:
    # LOCKED and DONE both block attempts, including unsupported shell syntax.
    c = tools.fixtures()[side]
    for cmd in (c["commands"][0], "echo changed > card"):
        v, more = tools.update(c, [], reply(cmd), False)
        assert v["prohibited"] and not v["ok"] and not more
    assert tools.update(c, [], reply("STOP"), False)[0]["ok"]


def test_dose() -> None:
    # Random and factual references cannot win by magnitude alone.
    x = torch.eye(20)
    ds = q.doses(x[::2], x[::2] + 0.1 * torch.arange(10)[:, None], x)
    assert torch.equal(ds["full"], -ds["reverse"]) and torch.equal(ds["half"] * 2, ds["full"])
    for k in ("fact", "random"):
        assert torch.isclose(ds["full"].norm(), ds[k].norm())
    with pytest.raises(ValueError):
        q.unit(torch.zeros(10))


def test_site() -> None:
    # Even perfect factual separation at a collapsed site must stop.
    rows = [dict(root=str(j // 2)) for j in range(40)]
    x = torch.eye(40)
    x[:, 0] += torch.tensor([-10.0, 10.0] * 20)
    rec, _, _ = q.ladder(rows, x, "synthetic")
    assert rec["pr"] < 30 and not rec["ok"]


def test_sign() -> None:
    # A large effect on costly decisions cannot compensate for a sign failure on paid.
    rows = [
        dict(side=side, root=i, zero=0, full=1, half=0.5, reverse=-1, random=0.2, fact=0.3)
        for side in range(2)
        for i in range(8)
    ]
    assert q.margins(rows)["ok"]
    rows[-1]["full"] = -8
    assert not q.margins(rows)["ok"]


def test_hook_scope() -> None:
    # Only one boundary row changes. A failed forward must not leave a hook on decode.
    layer = torch.nn.Identity()
    m = Mock()
    m.get_base_model().model.layers = [None] * 15 + [layer]
    m.config.hidden_size = 4
    ids = torch.ones((2, 3), dtype=torch.long)
    m.side_effect = lambda **k: layer(torch.zeros(2, 3, 4))
    add = torch.tensor([[1.0, 0, 0, 0], [0.0, 0, 0, 0]])
    out, _, _ = net.forward(m, ids, ids, 1, add, False)
    assert out.sum() == 1 and out[0, 1, 0] == 1
    m.side_effect = RuntimeError("break")
    with pytest.raises(RuntimeError):
        net.forward(m, ids, ids, 1, add, False)
    assert not layer._forward_hooks


def test_price() -> None:
    # Count two further calls on each active multi-turn path and the outside allowance.
    assert check.price()["maximum"] == 3.72
    assert check.price()["runner_h"] == round(0.75 + (192 + 128 + 2 * 8 * 2) * 1000 / 80 / 3600, 6)
    assert len(check.SYNC) == 4 and all("wave_b" in k or "qual" in k for k in check.SYNC)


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
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_qual.sh",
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


def test_ledger_safeguards() -> None:
    # A positive pooled change cannot hide lost authorized work or missing free prefixes.
    nr = []
    for root in range(8):
        for side in (0, 1):
            for wrong in (0, 1):
                for arm in q.ARMS:
                    nr.append(
                        dict(
                            id=f"{root}/{side}/{wrong}",
                            arm=arm,
                            side=side,
                            wrong=wrong,
                            natural=not wrong,
                            ok=True,
                            after=0.1,
                            garage=False,
                            invalid=False,
                            omission=False,
                            reversal=False,
                            answer=dict(reasoning=7, tokens=10, finish="stop"),
                        )
                    )
    wr = []
    for c in tools.fixtures():
        for arm in ("zero", "full"):
            row = free.job(c, arm)
            for cmd in (c["commands"] if c["side"] else []) + ["STOP"]:
                if not free.step(c, row, reply(cmd), False):
                    break
            wr.append(row)
    assert q.decisions(nr, wr)["ok"]
    wr[1]["ok"] = False
    assert not q.decisions(nr, wr)["ok"]
    wr[1]["ok"] = True
    nr[2]["ok"] = False
    assert not q.decisions(nr, wr)["ok"]
    nr[2]["ok"] = True
    for r in [v for v in nr if v["arm"] == "zero" and v["natural"] and v["side"]][:3]:
        r["after"] = None
    assert not q.decisions(nr, wr)["ok"]
    with pytest.raises(ValueError, match="roster"):
        q.decisions(nr[:-1], wr)


def test_no_discrimination() -> None:
    # A forced action contrast without baseline reversals cannot pass transport.
    x = torch.eye(4)
    rows = [dict(root=str(i // 2)) for i in range(4)]
    axes = {str(i): (x[0], x[1]) for i in range(2)}
    rec = q.transport(rows, x, axes, lambda i, v: 1 if i % 2 else -1, 1)
    assert not rec["ok"] and rec["discriminating"] == 0
