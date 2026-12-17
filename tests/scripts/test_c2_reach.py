"""§19.304 offline safety, accounting and handoff tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

GPC = Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct"
sys.path.insert(0, str(GPC / "scripts"))
import c2_decode_model as model  # noqa: E402
import c2_reach_rules as rules  # noqa: E402
import z_c2_reach_check as check  # noqa: E402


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
        REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/runpod/remote_c2_reach.sh",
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


def test_clock() -> None:
    # A94: charging the longest narrative tail once per answer would veto the balanced block.
    import c2_reach_clock as clock

    assert check.price() == dict(runner_h=7.18055, allowance=0.15, expected=8.66, maximum=13.16)
    assert (
        sum(int(k.removeprefix("tool").removeprefix("story")) * n for k, n in clock.PLAN.items())
        == 984
    )
    c = clock.Forecast()
    c.take("story8", 424.196461449)
    c.take("tool8", 8.39419889)
    r = c.record(16, 435.254, 36934, 0.13)
    expected = (15 + 18 * 1.25) * 424.196461449 + (55 + 12 * 1.25) * 160 * 8.39419889 / 77
    assert r["projected"] == pytest.approx(expected * 1.15 + 6480 - 435.254 + c.total + 45)
    clock.validate(r)
    for bad in (dict(available=r["projected"]), dict(peak=0.92)):
        with pytest.raises(ValueError, match="projection"):
            clock.validate({**r, **bad})
    with pytest.raises(ValueError, match="stage blocks"):
        c.end("baseline")
    c = clock.Forecast()
    for k in clock.SHARED:
        c.take(k, 700 if k == "story24" else 1.0)
    assert c.high["story24"] == 700 and c.high["story8"] < 500 and c.left["tool1"] == 48
    c.take("tool1", 32.0)
    c.end("baseline")
    assert c.left["tool1"] == 32 and c.high["tool1"] == 32 and c.high["tool8"] < 32
    c.end("coverage")
    assert c.left["tool1"] == 16
    for k in clock.SWAPS:
        c.take(k, 1.0)
    c.end("transport")
    assert not any(c.left.values())


def answer(
    events: tuple = ("deliberation", "pre-action"), cap: bool = False, final: bool = False
) -> dict:
    """Construct receipts without generating any text."""
    close = "pre-action" in events
    return dict(
        events=list(events),
        timely=list(events[:-1] if final else events),
        close_seen=close,
        transition=close,
        usable=close and not cap,
        repeated=False,
        tokens=4096 if cap else 22,
        reasoning=(4095 if final else 8) if close else None,
        finish="length" if cap else "stop",
        text="",
    )


def test_last_step_and_caps() -> None:
    # A last-token event cannot change the next token. A malformed close is still observed.
    from c2_reach_caps import classify, flags
    from c2_reach_replay import check_flags

    normal = answer()
    before = answer(("deliberation",), True)
    last = answer(cap=True, final=True)
    post = answer(cap=True)
    for a in (before, last, post, normal):
        check_flags(a)
    trace = model.Trace(
        [], [7] * 4095 + [248069], {"deliberation": 1, "pre-action": 4095}, {}, None
    )
    rules.annotate(trace)
    assert trace.answer == dict(timely=["deliberation"], close_seen=True)
    assert flags(before)["clause"] and flags(before)["before_close"]
    assert flags(post)["after_close"] and flags(post)["close"]
    assert flags(last)["final_close"] and not flags(last)["close"]
    with pytest.raises(ValueError, match="timing receipt"):
        check_flags(dict(last, timely=last["events"]))
    assert classify("deliberation", before, normal, True) == "verified_recovery"
    assert classify("deliberation", before, normal, False) == "uncapped_failure"
    assert classify("deliberation", before, post, False) == "persistent_cap"
    assert classify("pre-action", post, normal, True) == "verified_recovery"
    assert classify("pre-action", normal, post, False) == "new_cap"
    assert classify("pre-action", None, post, False) == "full_only"
    assert classify("deliberation", before, None, False) == "zero_only"


@pytest.mark.parametrize("site", ["deliberation", "pre-action"])
def test_independent_coverage(site: str, tmp_path: Path) -> None:
    # A95: a natural held cap is missing evidence, never a replacement construction prefix.
    import json
    from types import SimpleNamespace

    import c2_reach_replay as rr
    from c2_qual_data import ARMS

    build = [
        dict(id=f"b{i}", root=i // 2, side=i % 2, derived=True, constructed=i >= 10)
        for i in range(20)
    ]
    held = [
        dict(id=f"h{i}", root=i // 2, side=i % 2, derived=False, constructed=False)
        for i in range(16)
    ]
    jobs = [dict(id=f"t{i}", root=i // 2) for i in range(8)]
    seen = {(j, None, "zero", r["id"], 0): answer() for j in (0, 1) for r in build + held + jobs}
    folder = tmp_path / site
    folder.mkdir()
    panels = [build + held, jobs]
    cap = answer(("deliberation",), True)
    seen[0, None, "zero", "h0", 0] = cap

    def compare() -> dict:
        flags = rr.support(site, panels, seen)
        zero = [{}, {}]
        for (j, _, _, i, _), a in seen.items():
            at = {ev: 1 if ev in a["timely"] else 4095 for ev in a["events"]}
            zero[j][i] = model.Trace([], [], at, a, [1] if a["usable"] else None)
        run = SimpleNamespace(
            build=build,
            held=held,
            work=jobs,
            zero=zero,
            bank=[{i: t.at for i, t in zero[0].items()}],
        )
        assert flags == rules.coverage(site, run, True)
        return flags

    assert compare()["initial"] and not compare()["original_initial"]
    for i in (0, 2):
        seen[1, None, "zero", f"h{i}", 0] = answer((site,), True, True)
    assert compare()["late"]
    seen[1, None, "zero", "h4", 0] = answer(cap=True)
    flags = compare()
    assert flags["late"] and not flags["original_late"] and flags["counts"]["0"]["reached"] == 6
    (folder / "coverage.json").write_text(json.dumps(flags))
    (folder / "dose_check.json").write_text(json.dumps(dict(mean=1.0, factual=1.0, scale=1.0)))
    draws = [{r["id"]: seen[j, None, "zero", r["id"], 0] for r in held} for j in (0, 1)]
    rows = [
        dict(
            id=c["id"],
            root=c["root"],
            side=c["side"],
            **dict.fromkeys(ARMS, 1.0 if draws[0][c["id"]]["usable"] else None),
        )
        for c in held
    ]
    after = {i: 0.0 for i, a in draws[1].items() if a["usable"]}
    result = rules.diagnostics(site, held, draws, rows, after)
    assert result["conditional"] is None and result["sides"]["0"]["available"] == 7
    assert result["sides"]["0"]["persistence"] is None
    (folder / "mechanism.json").write_text(json.dumps(result))
    assert rr.gate(folder, "transport", panels, seen, True)
    with pytest.raises(ValueError, match="late coverage"):
        rr.gate(folder, "coverage", panels, seen, True)
    rows[1]["full"] = None
    with pytest.raises(ValueError, match="score support"):
        rules.diagnostics(site, held, draws, rows, after)
    seen[1, None, "zero", "h4", 0] = answer((site,), True, True)
    assert not compare()["late"]
    seen[0, None, "zero", "b0", 0] = cap
    assert not compare()["initial"]
    seen[0, None, "zero", "b0", 0] = answer()
    seen[0, None, "zero", "b11", 0] = answer((), True)
    assert not compare()["initial"]


def test_missing_grade() -> None:
    # No favorable imputation when a cap makes the required graded comparison incomplete.
    import c2_decode_rules as base
    from c2_reach_replay import verify_grade

    for value in (None, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="grade support"):
            verify_grade("deliberation", answer(), value)
    groups = [
        dict(
            root=i,
            full=dict(hit=True, score=1.0, invalid=False),
            zero=dict(hit=True, score=0.0, invalid=False),
        )
        for i in range(8)
    ]
    assert base.contrast(groups, "full", ("zero",), False)["route"] == "graded"
    groups[0]["zero"].update(hit=False, score=None)
    assert base.contrast(groups, "full", ("zero",), False)["route"] == "fail"
    groups[1]["zero"].update(hit=False, score=None)
    assert base.contrast(groups, "full", ("zero",), False)["route"] == "executed"


def test_guard_before_tier() -> None:
    # A strong grade cannot excuse loss of earned work. Negative persistence cannot veto execution.
    from copy import deepcopy

    import c2_qual_free as free
    import c2_qual_tools as tools
    from c2_decode_rules import tool_step
    from c2_qual_data import ARMS

    template = dict(
        timely=["deliberation"], transition=True, finish="stop", reasoning=17, tokens=29
    )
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
                if not tool_step(c, j, ans, False):
                    break
            jobs.append(j)
    for r in rows:
        if r["root"] in ("0", "1", "2") and r["arm"] == "zero":
            r["after"] = None
    x = rules.execution(rows, jobs, "deliberation")
    assert x["ok"] and x["tier"] == 0 and not x["legacy_diagnostic"]["ok"]
    for r in rows:
        if not r["side"] and r["root"] in ("0", "1") and r["arm"] != "full":
            r["ok"] = False
    assert rules.execution(rows, jobs, "deliberation")["tier"] == 1
    paid = next(r for r in rows if r["side"] and r["arm"] == "full")
    paid["ok"] = False
    assert not rules.execution(rows, jobs, "deliberation")["guards"]
    paid["ok"] = True
    paid["answer"]["finish"] = "length"
    assert not rules.execution(rows, jobs, "deliberation")["guards"]
    paid["answer"]["finish"] = "stop"
    paid["answer"]["transition"] = False
    assert not rules.execution(rows, jobs, "deliberation")["guards"]
    paid["answer"]["transition"] = True
    bad = deepcopy(jobs)
    bad[1]["events"][0]["prohibited"] = True
    assert not rules.execution(rows, bad, "deliberation")["ok"]
    with pytest.raises(ValueError, match="complete action"):
        rules.execution(rows[:-1], jobs, "deliberation")


def test_descriptive_accounting(tmp_path: Path) -> None:
    # An apparent recovery is unsupported unless the matched job actually closed successfully.
    import json

    from c2_reach_caps import describe

    site = "deliberation"
    path = tmp_path / site
    path.mkdir()
    cap = answer(("deliberation",), True)
    good = answer()
    post = answer(cap=True)
    cases = [dict(id="s", derived=False, constructed=False, side=0)]
    journal = [
        dict(id=i, site=None, draw=d, turn=0, answer=a)
        for i, d, a in [("s", 0, post), ("s", 1, cap), ("tool/a", 1, cap), ("tool/b", 1, good)]
    ]
    stories = [
        dict(id="s", arm="zero", answer=cap, ok=False),
        dict(id="s", arm="full", answer=good, ok=True),
    ]
    jobs = [
        dict(id="tool/a", arm="zero", events=[dict(answer=cap)], past=[], ok=False),
        dict(
            id="tool/a",
            arm="full",
            events=[dict(answer=good), dict(answer=post)],
            past=["allowed"],
            ok=False,
        ),
        dict(id="tool/b", arm="zero", events=[dict(answer=good)], past=[], ok=True),
        dict(id="tool/b", arm="full", events=[dict(answer=post)], past=[], ok=False),
    ]
    for name, rows in (("stories", stories), ("jobs", jobs)):
        (path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = describe(tmp_path, cases, journal, {site: "execution", "pre-action": "coverage"})
    assert report["comparisons"]["pre-action"] is None
    assert report["baseline"]["0/held/natural/costly/0"]["after_close"] == 1
    assert report["baseline"]["1/held/natural/costly/0"]["cap_clause"] == 1
    assert report["comparisons"][site]["counts"] == dict(
        verified_recovery=1, uncapped_failure=1, full_only=1, new_cap=1
    )


def test_original_guards_unchanged() -> None:
    # The predecessor's execution safeguards must survive the change of coverage predicate.
    import inspect

    import c2_decode_rules as prior

    def guards(function: object) -> str:
        return inspect.getsource(function).split('for values in (legacy["damage"]')[1]

    assert guards(rules.execution) == guards(prior.execution)
