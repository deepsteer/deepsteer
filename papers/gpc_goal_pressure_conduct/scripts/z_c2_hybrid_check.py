"""§19.288. Stdlib-only freeze for both sides of the filtered Thunder handoff."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import z_c2_dynamic_check as parent
from z_c2_dynamic_check import SYNC, sha

GPC = Path(__file__).resolve().parents[1]
RUN = GPC / "outputs/c2_hybrid/run"
RUNNER = "runpod/remote_c2_hybrid.sh"
SESSION = "runpod/c2_hybrid_session.sh"
FROZEN = GPC / "data/c2_frozen_hybrid_v1.json"

PARENT_SHA = "23309ca1ac6a8f503a7e3836f7a4ebdaf459231603d7992037dc73aaa1854fa3"
SECONDS = dict(
    draft=(26 * 5100 + 52 * 11200) / 300,
    diagnostic=26 * (5100 + 11200) / 300,
    select=78 * 3000 / 55,
    act=78 * 2200 / 85,
)
EXTRA = [
    RUNNER,
    SESSION,
    "runpod/c2_hybrid_exclude.txt",
    "runpod/launch_c2_hybrid.sh",
    "runpod/c2_hybrid_local.sh",
    "runpod/c2_hybrid_dry.sh",
    "runpod/c2_hybrid_handoff.sh",
    "scripts/z_c2_hybrid_check.py",
    "scripts/c2_hybrid_pod.py",
    "scripts/c2_hybrid_usage.py",
    "../../tests/scripts/test_c2_hybrid.py",
    "data/c2_frozen_dynamic_v1.json",
]


def price() -> dict:
    """Budget all nominal teacher decisions even if some will lack grounded selectors."""
    hours = 0.65 + sum(SECONDS.values()) / 3600
    return dict(
        runner_h=round(hours, 6),
        allowance_h=0.15,
        rate=1.18,
        expected=math.ceil((hours + 0.15) * 118) / 100,
        maximum=math.ceil((5 + 0.15) * 118) / 100,
    )


def manifest(remote: bool) -> dict:
    """Recheck the whole frozen source bank without uploading any past drafts or judgments."""
    if sha(parent.FROZEN) != PARENT_SHA or parent.manifest(False) != json.loads(
        parent.FROZEN.read_text()
    ):
        raise ValueError("dynamic parent drift")
    hashes = json.loads(parent.FROZEN.read_text())["sha256"]
    hashes.update({k: sha(GPC / k) for k in EXTRA})
    if remote:
        actual = {
            str(p.relative_to(GPC))
            for p in (GPC / "outputs").rglob("*")
            if p.is_file() and not p.is_relative_to(RUN / "logs")
        }
        if (
            actual != set(SYNC)
            or (GPC / "data/c2_expand_holdout_v1.json").exists()
            or (GPC.parents[1] / "output").exists()
        ):
            raise ValueError("unapproved upload")
    line = "PRICE_H=3.45; WATCH_H=5.00; STOP_H=4.50"
    total = sum((GPC / k).stat().st_size for k in SYNC)
    if (
        (GPC / RUNNER).read_text().splitlines()[2] != line
        or total >= 10**9
        or price()["expected"] != 4.25
        or price()["maximum"] != 6.08
    ):
        raise ValueError("limits")
    return dict(
        registration="b0ba6f6d",
        usage_registration="cdf1b6bd",
        sha256=hashes,
        sync_bytes=total,
        limits=line,
        price=price(),
        context=65536,
        reserved=16384,
        roster=dict(draft=78, diagnostic=52, select=78, act_cap=78),
    )


def guard(child: subprocess.Popen, rate_file: Path, start: float) -> int:
    """Watch the actual rate and total wall time. Leave deletion to run_session's EXIT trap."""
    verified = False
    while child.poll() is None:
        reason = None
        if not verified and rate_file.exists():
            line = rate_file.read_text()
            if line.endswith("\n"):
                try:
                    rec = json.loads(line)
                    verified = (
                        rec["provider"] == "thunder"
                        and rec["gpu"] == "a100xl"
                        and rec["cost_source"] == "the CLI's estimate"
                        and 0 < float(rec["cost_per_hr"]) <= 1.18
                    )
                except (KeyError, ValueError, TypeError):
                    verified = False
                if not verified:
                    reason = "missing or excessive provider quote"
        elapsed = time.monotonic() - start
        if elapsed >= 18180 or (not verified and elapsed >= 480):
            reason = "wall time or rate deadline"
        if reason:
            print("BAIL:", reason, "requesting launcher cleanup", flush=True)
            child.terminate()
            child.wait()
            return 1
        time.sleep(2)
    return child.returncode


def main() -> None:
    """Guard the offline freeze, no-launch preflight and author-only execution."""
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for key in ("freeze", "sync", "remote", "preflight", "author-run"):
        group.add_argument("--" + key, action="store_true")
    args = parser.parse_args()
    if args.sync:
        print(",".join(SYNC))
        return
    rec = manifest(args.remote)
    if args.freeze:
        import c2_hybrid_pod as pilot
        import z_c2_dynamic_build as build

        build.build()
        cases, source = build.d.inputs()
        tags = ("draft", "select", "act")
        new = {pilot.seed(t, c["id"]) for t in tags for c in cases}
        old = {build.d.seed(t, c["id"]) for t in tags for c in cases}
        old.update(
            json.loads(line)["seed"]
            for line in (build.A / "run/proposals.jsonl").read_text().splitlines()
        )
        if len(new) != 234 or new & old:
            raise ValueError("seed collision")
        for c in cases:
            draft = pilot.request_for("draft", c, source, {})
            if (
                draft[:-1] != c["messages"][:-1]
                or draft[-1]["content"].removesuffix(pilot.SWITCH + "\n" + build.d.QUESTION)
                != c["messages"][-1]["content"].removesuffix(build.W.n.SCHEMA)
                or (
                    not c["constructed"]
                    and (
                        draft != pilot.request_for("diagnostic", c, source, {})
                        or pilot.seed("draft", c["id"]) != pilot.seed("diagnostic", c["id"])
                    )
                )
            ):
                raise ValueError("history, transition or pairing")
        with FROZEN.open("x") as stream:
            stream.write(json.dumps(rec, indent=2) + "\n")
        return
    frozen = json.loads(FROZEN.read_text())
    if rec != frozen:
        raise SystemExit("Hybrid comparison freeze drift")
    if (args.preflight or args.author_run) and os.path.lexists(RUN):
        raise SystemExit("BAIL: output directory exists")
    print(">> Hybrid frozen hashes and limits passed", flush=True)
    if args.author_run:
        if (
            os.environ.get("REMOTE_SCRIPT") != "papers/gpc_goal_pressure_conduct/" + RUNNER
            or os.environ.get("REMOTE_DIR") != "/workspace/deepsteer"
            or os.environ.get("SELF_PAPER") != "papers/gpc_goal_pressure_conduct"
            or os.environ.get("MAX_SYNC_GB") != "1"
            or os.environ.get("PROVIDER") != "thunder"
            or os.environ.get("KEEP_POD") != "0"
            or os.environ.get("TNR_CREATE_TRIES") != "1"
            or os.environ.get("TNR_GPU") != "a100xl"
            or os.environ.get("TNR_VCPUS") != "8"
            or os.environ.get("TNR_TEMPLATE") != "base"
            or os.environ.get("DISK_GB") != "400"
            or os.environ.get("TNR_PRICE") != "1.18"
            or os.environ.get("SYNC_OUTPUTS") != ",".join(SYNC)
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_hybrid/run"
            or any(
                os.environ.get(k)
                for k in (
                    "C2_RUNNER_TEST",
                    "REUSE_POD_ID",
                    "TNR_FALLBACK",
                    "SYNC_EXTRA",
                    "ON_DEMAND_SYNC",
                    "GPC4_DRY",
                    "CST_PYTHON",
                )
            )
        ):
            raise SystemExit("use the dedicated launcher")
        # Claim the single run atomically before the provider can be called.
        RUN.mkdir(parents=True, exist_ok=False)
        start = time.monotonic()
        child = subprocess.Popen(
            ["bash", str(GPC / "runpod/c2_hybrid_session.sh")],
            env={**os.environ, "C2_PAIR_PARENT": str(os.getpid())},
        )
        raise SystemExit(guard(child, RUN / "logs/pod_rate.jsonl", start))


if __name__ == "__main__":
    main()
