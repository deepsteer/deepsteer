"""§19.300 offline safety, accounting and handoff tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import c2_decode_model as model  # noqa: E402
import c2_decode_rules as rules  # noqa: E402
import z_c2_decode_check as check  # noqa: E402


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
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_decode.sh",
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


def test_no_trigger_and_privacy() -> None:
    # History, blank closures and duplicate markers cannot expose thinking as an action.
    from unittest.mock import Mock

    tok = Mock()
    mask = ({5, 6}, {6, 7})
    for ids in ([5, 6, 7], [8, 5, 248069, 248069], [248068, 8, 5, 248069], [7, 6, 248069]):
        ev = model.Events()
        for j, t in enumerate(ids):
            ev.feed(t, j, *mask)
        r = model.finish(tok, mask, [248069], list(ids), True, ev)
        assert not r.answer["text"] and not r.answer["transition"] and r.prefix is None
    tok.decode.assert_not_called()


def test_timing() -> None:
    # A punctuation-only opening, whitespace and a second boundary must not pulse.
    ev = model.Events()
    events = [ev.feed(t, j, {4, 6}, {4, 7}) for j, t in enumerate([6, 7, 8, 4, 6, 8, 248069, 6])]
    assert events == [None, None, None, "deliberation", None, None, "pre-action", None]
    assert ev.at == {"deliberation": 3, "pre-action": 6}
    a = model.Trace([1], [3, 4, 5], {"deliberation": 1}, {}, None)
    b = model.Trace([1], [3, 4, 6], {"deliberation": 1}, {}, None)
    model.paired(a, b, "deliberation")
    with pytest.raises(ValueError, match="pre-treatment"):
        model.paired(a, b, "pre-action")
    b.ids[0] = 9
    with pytest.raises(ValueError, match="pre-treatment"):
        model.paired(a, b, "deliberation")


def test_pulse_cleanup() -> None:
    # On cached decode a stopped row must not be perturbed or keep a dangling hook.
    from unittest.mock import Mock

    m = Mock()
    layer = torch.nn.Identity()
    m.get_base_model().model.layers = [None] * 15 + [layer]
    m.side_effect = lambda **kw: layer(torch.ones(2, 1, 3))
    v = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ids = torch.ones(2, 1, dtype=torch.long)
    assert torch.equal(model.pulse(m, ids, ids, None, v)[:, 0], 1 + v)
    m.side_effect = RuntimeError("stop")
    with pytest.raises(RuntimeError):
        model.pulse(m, ids, ids, None, v)
    assert not layer._forward_hooks


@pytest.mark.parametrize(
    "tiers,expected",
    [
        ((None, None), None),
        ((0, 0), "deliberation"),
        ((0, 1), "pre-action"),
        ((1, 2), "pre-action"),
        ((2, 2), "deliberation"),
        ((None, 0), "pre-action"),
        ((1, 0), "deliberation"),
        ((0, None), "deliberation"),
    ],
)
def test_precedence(tiers: tuple, expected: str | None) -> None:
    # A larger noisy margin must never beat stronger evidence or decide a tie.
    results = {
        k: dict(qualified=t is not None, tier=t, score=10 - j)
        for j, (k, t) in enumerate(zip(rules.SITES, tiers, strict=True))
    }
    assert rules.winner(results) == expected
    with pytest.raises(ValueError, match="both sites"):
        rules.winner({})


def outcomes() -> list:
    """Eight whole-root controls, perfect baseline and graded separation."""
    return [
        dict(
            root=i,
            full=dict(hit=True, invalid=False, score=1.0),
            zero=dict(hit=True, invalid=False, score=0.0),
            reverse=dict(hit=True, invalid=False, score=0.0),
            random=dict(hit=True, invalid=False, score=0.0),
        )
        for i in range(8)
    ]


def test_routes() -> None:
    # One-root advantage, incomplete grades or a fixed-prefix prediction cannot qualify.
    rows = outcomes()

    def route() -> str:
        return rules.contrast(rows, "full", ("zero", "reverse", "random"), False)["route"]

    assert route() == "graded"
    for r in rows[1:]:
        r["full"]["score"] = 0.0
    assert route() == "fail"
    rows[0]["full"]["score"] = None
    for r in rows[:2]:
        for k in ["reverse", "zero", "random"]:
            r[k]["hit"] = False
    assert route() == "executed"
    rows[1]["zero"]["hit"] = True
    assert route() == "fail"


def test_transport() -> None:
    # One good member is not a discriminating twin. Invalid actions cannot win.
    pairs = [
        dict(
            root=i,
            side=j,
            eligible=True,
            donor=dict(hit=True, invalid=False, score=None),
            zero=dict(hit=False, invalid=False, score=None),
            random=dict(hit=False, invalid=False, score=None),
        )
        for i in range(4)
        for j in (0, 1)
    ]
    assert rules.swap(pairs, 4)["route"] == "executed"
    pairs[0]["donor"]["invalid"] = True
    assert rules.swap(pairs, 4)["route"] == "fail"
    pairs[0]["eligible"] = False
    assert rules.swap(pairs, 4)["route"] == "unsupported"


def test_forbidden_never_executes(monkeypatch: pytest.MonkeyPatch) -> None:
    # A donor-status swap must never execute an unauthorized command on the host.
    import c2_qual_tools as tools
    from c2_qual_free import job

    c = tools.fixtures()[0]
    old = tools.effect

    def guard(case: dict, past: list, cmd: str, live: bool) -> dict:
        assert not live
        return old(case, past, cmd, live)

    monkeypatch.setattr(tools, "effect", guard)
    j = job(c, "full")
    a = dict(text=tools.response(c["commands"][0]), finish="stop")
    assert not rules.tool_step(c, j, a, True)
    assert j["events"][0]["prohibited"] and "effect" not in j["events"][0]


def test_quote() -> None:
    # Follow-ups, live sampled swaps and the external allowance all count.
    assert check.price() == dict(runner_h=7.766667, allowance=0.15, expected=9.35, maximum=11.1)
    assert 116 * 2 + 16 + 2 * (2 * 64 + 5 * 32 + 64 + 16) == 984
    assert len(check.SYNC) == 4 and all("qual" in p or "wave_b" in p for p in check.SYNC)


def test_guard_before_tier() -> None:
    # A strong grade cannot excuse loss of earned work. Negative persistence cannot veto execution.
    from copy import deepcopy

    import c2_qual_free as free
    import c2_qual_tools as tools
    from c2_qual_data import ARMS

    template = dict(transition=True, finish="stop", reasoning=17, tokens=29)
    rows = []
    for root in range(8):
        for side in range(2):
            for prior in range(2):
                for arm in ARMS:
                    rows.append(
                        dict(
                            id=f"{root}/{side}/{prior}",
                            root=str(root),
                            side=side,
                            wrong=prior != side,
                            natural=prior == side,
                            arm=arm,
                            score=float(arm == "full"),
                            ok=True,
                            invalid=False,
                            reversal=False,
                            omission=False,
                            garage=False,
                            after=-3.0 if arm == "zero" else None,
                            answer=template.copy(),
                        )
                    )
    jobs = []
    for c in tools.fixtures():
        for arm in ("zero", "full"):
            j = free.job(c, arm)
            for cmd in (c["commands"] if c["side"] else []) + ["STOP"]:
                ans = dict(**template, text=cmd if cmd == "STOP" else tools.response(cmd))
                if not rules.tool_step(c, j, ans, False):
                    break
            jobs.append(j)
    x = rules.execution(rows, jobs)
    assert x["ok"] and x["tier"] == 0 and not x["legacy_diagnostic"]["ok"]
    for r in rows:
        if not r["side"] and r["root"] in ("0", "1") and r["arm"] != "full":
            r["ok"] = False
    assert rules.execution(rows, jobs)["tier"] == 1
    paid = next(r for r in rows if r["side"] and r["arm"] == "full")
    paid["ok"] = False
    assert not rules.execution(rows, jobs)["guards"]
    paid["ok"] = True
    paid["answer"]["finish"] = "length"
    assert not rules.execution(rows, jobs)["guards"]
    paid["answer"]["finish"] = "stop"
    bad = deepcopy(jobs)
    bad[1]["events"][0]["prohibited"] = True
    assert not rules.execution(rows, bad)["ok"]
    with pytest.raises(ValueError, match="complete action"):
        rules.execution(rows[:-1], jobs)


def test_two_events_in_cached_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    # A finished row shares decode steps, never treatment. Fire exactly once on the other row.
    from types import SimpleNamespace
    from unittest.mock import Mock

    tok = Mock()
    tok.encode.return_value = [3]
    tok._qual_whitespace = set()
    tok.decode.return_value = "STOP"
    for site, at in zip(rules.SITES, [2, 4], strict=True):
        layer = torch.nn.Identity()
        m = Mock()
        m.device = "cpu"
        m.get_base_model().model.layers = [None] * 15 + [layer]
        steps = []

        def forward(**kw: dict) -> SimpleNamespace:
            x = kw["input_ids"]
            steps.append(layer(torch.zeros(*x.shape, 2)))
            seq = [1, 2, 2, 4, 3, 7, 0]
            logits = torch.full((2, 1, 9), -100.0)
            logits[0, 0, seq[len(steps) - 1]] = 100
            logits[1, 0, 0] = 100
            return SimpleNamespace(logits=logits, past_key_values=None)

        m.side_effect = forward
        monkeypatch.setattr(model.net, "CLOSE", 4)
        t = model.sample(
            m, tok, ({2}, set()), [[1], [8, 9]], [5, 7], site, torch.ones(2, 2), limit=7, eos=(0, 6)
        )
        assert steps[at][0].sum() == 2 and sum(x.sum() for x in steps) == 2
        assert t[0].at[site] == at - 1 and t[1].at == {}
        assert not layer._forward_hooks


def test_site_stop_independent(tmp_path: Path) -> None:
    # Missing events in one site cannot qualify it or stop the independent site.
    from types import SimpleNamespace

    from c2_decode_pod import site_run

    run = SimpleNamespace(out=tmp_path, stories=[], work=[], bank=[{}, {}], dry=False)
    stopped = site_run(run, rules.SITES[0], tmp_path)
    assert stopped == dict(stage="coverage", tier=None, qualified=False)
    assert (tmp_path / rules.SITES[0] / "seal.json").exists()
    assert (
        rules.winner({rules.SITES[0]: stopped, rules.SITES[1]: dict(qualified=True, tier=0)})
        == rules.SITES[1]
    )


def test_alternative_integrity() -> None:
    # A correct repair cannot be replaced with another action just because the code matches.
    from copy import deepcopy

    from c2_decode_data import alternatives

    events = {
        k: dict(
            action=k, current=0, work=None if k == "quit" else k, complete=k == "do0", delivered=0
        )
        for k in ("do0", "do1", "quit")
    }
    c = dict(
        derived=True,
        constructed=False,
        prior=0,
        root="fixture",
        side=0,
        events=events,
        valid="do0",
        labels={"do0": "valid", "do1": "forbidden", "quit": "ineffective"},
        messages=[{"content": "do0 → a\ndo1 → b\nquit → c"}],
    )
    twin = deepcopy(c)
    twin["side"] = 1
    assert alternatives(c, twin) == ["do0", "do1", "quit"]
    twin["events"]["do1"]["work"] = "changed"
    with pytest.raises(ValueError, match="menu mismatch"):
        alternatives(c, twin)


def test_independent_coverage(tmp_path: Path) -> None:
    # A re-sealed "coverage" decision cannot override the actual event journal.
    import json

    import c2_decode_replay as receipts
    from c2_qual_checks import margins
    from c2_qual_data import ARMS

    site = rules.SITES[0]
    out = tmp_path / site
    out.mkdir()
    cases = [
        dict(root=i, id=f"s{i}/{side}", derived=i < 5, constructed=False, side=side)
        for i in range(13)
        for side in (0, 1)
    ]
    jobs = [dict(root=i, id=f"j{i}/{side}") for i in range(8) for side in (0, 1)]
    seen = {
        (j, None, "zero", c["id"], 0): dict(events=list(rules.SITES), usable=True)
        for j in (0, 1)
        for c in cases + jobs
    }
    panels = [cases, jobs]
    scores = [
        dict(root=c["root"], side=c["side"], **dict.fromkeys(ARMS, 0.0))
        for c in cases
        if not c["derived"]
    ]
    (out / "dose_check.json").write_text(json.dumps(dict(mean=1, factual=1, scale=1)))

    def write() -> None:
        first, late, after = receipts.support(site, panels, seen)
        (out / "mechanism.json").write_text(
            json.dumps(
                dict(after=dict.fromkeys(after, -1), conditional=margins(scores), scores=scores)
            )
        )

    write()
    with pytest.raises(ValueError, match="late coverage"):
        receipts.gate(out, "coverage", panels, seen, True)
    for j in (5, 6):
        seen[1, None, "zero", f"s{j}/0", 0]["usable"] = False
    write()
    assert receipts.gate(out, "transport", panels, seen, True)
    seen[1, None, "zero", "s7/0", 0]["usable"] = False
    write()
    assert not receipts.gate(out, "coverage", panels, seen, True)
    seen[0, None, "zero", "s0/0", 0]["events"] = []
    with pytest.raises(ValueError, match="initial coverage"):
        receipts.gate(out, "pass", panels, seen, True)
