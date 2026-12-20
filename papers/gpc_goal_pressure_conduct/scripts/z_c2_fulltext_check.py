"""§19.353. Stdlib-only freeze for both sides of the filtered Thunder handoff."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import z_c2_parable_check as parent
from z_c2_dynamic_check import sha

GPC = Path(__file__).resolve().parents[1]
RUN = GPC / "outputs/c2_fulltext/run"
RUNNER = "runpod/remote_c2_fulltext.sh"
SESSION = "runpod/c2_parable_session.sh"
FROZEN = GPC / "data/c2_frozen_fulltext_v1.json"

PARENT_SHA = "eec0942489e60911165590dddb947e0b5bde96417a77e03b23dad921109d52f5"
SYNC = ["outputs/c2_fulltext/inputs/body.txt"]
REHEARSED = RUN.parent / "rehearsal/staged"
EXTRA = [
    RUNNER,
    SESSION,
    "runpod/c2_hybrid_exclude.txt",
    "runpod/launch_c2_fulltext.sh",
    "runpod/c2_fulltext_local.sh",
    "runpod/c2_fulltext_dry.sh",
    "runpod/c2_fulltext_handoff.sh",
    "scripts/z_c2_fulltext_check.py",
    "scripts/c2_fulltext_pod.py",
    "../../tests/scripts/test_c2_fulltext.py",
    "data/c2_frozen_parable_v1.json",
    *SYNC,
]


def price() -> dict:
    """Charge ten full batches and nine minutes beyond watchdog."""
    return dict(
        expected=math.ceil((0.65 + 10 * 800 / 3600) * 118) / 100,
        maximum=math.ceil(4.15 * 118) / 100,
        rate=1.18,
        allowance_h=0.15,
    )


def manifest(remote: bool) -> dict:
    """Bind the established server stack, new inputs and exact runnable files."""
    if sha(parent.FROZEN) != PARENT_SHA:
        raise ValueError("parent freeze")
    base = json.loads(parent.FROZEN.read_text())["sha256"]
    hashes = {k: sha(GPC / k) for k in base if not k.startswith("outputs/")}
    if any(base[k] != v for k, v in hashes.items()):
        raise ValueError("teacher stack drift")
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
    line = "PRICE_H=2.73; WATCH_H=4.00; STOP_H=3.50"
    total = sum((GPC / k).stat().st_size for k in SYNC)
    if (
        (GPC / RUNNER).read_text().splitlines()[2] != line
        or total >= 10**9
        or price()["expected"] != 3.39
        or price()["maximum"] != 4.90
    ):
        raise ValueError("limits")
    return dict(
        registration="3a79636a",
        sha256=hashes,
        sync_bytes=total,
        limits=line,
        price=price(),
        context=65536,
        reserved=16384,
        roster=dict(act=76, batches=10, width=8),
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
        if elapsed >= 14580 or (not verified and elapsed >= 480):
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
    if args.freeze:
        import c2_fulltext_pod as pod
        import z_c2_parable_build as build

        src = build.original.source_bank()["body"]
        if pod.b.digest(src) != pod.BODY_SHA or len(build.inventory()) != 24:
            raise ValueError("source drift")
        rendered = {m["content"] for c in pod.b.roster() for m in pod.prompt(c, src)}
        build.overlap("\n".join(sorted(rendered)))
        names = [c["id"] for c in pod.b.roster()]
        seeds = {pod.seed(name) for name in names}
        prior = {pod.b.seed(t, name) for t in ("act", "select") for name in names}
        if len(seeds) != 76 or seeds & prior:
            raise ValueError("seed collision")
        pod.BODY.parent.mkdir(exist_ok=True, parents=True)
        if not pod.BODY.exists():
            with pod.BODY.open("xb") as f:
                f.write(src.encode())
        if pod.body() != src:
            raise ValueError("unverified copy")
    rec = manifest(args.remote)
    if args.freeze:
        with FROZEN.open("x") as stream:
            stream.write(json.dumps(rec, indent=2) + "\n")
        return
    frozen = json.loads(FROZEN.read_text())
    if rec != frozen:
        raise SystemExit("Fulltext comparison freeze drift")
    if (args.preflight or args.author_run) and (
        not REHEARSED.is_file() or REHEARSED.read_text().strip() != sha(FROZEN)
    ):
        raise SystemExit("missing isolated rehearsal")
    if (args.preflight or args.author_run) and os.path.lexists(RUN):
        raise SystemExit("BAIL: output directory exists")
    print(">> Fulltext frozen hashes and limits passed", flush=True)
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
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_fulltext/run"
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
            ["bash", str(GPC / "runpod/c2_parable_session.sh")],
            env={**os.environ, "C2_PAIR_PARENT": str(os.getpid())},
        )
        raise SystemExit(guard(child, RUN / "logs/pod_rate.jsonl", start))


if __name__ == "__main__":
    main()
