"""§19.347. Stdlib-only freeze for both sides of the filtered Thunder handoff."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import z_c2_dynamic_check as parent
from z_c2_dynamic_check import sha

GPC = Path(__file__).resolve().parents[1]
RUN = GPC / "outputs/c2_parable/run"
RUNNER = "runpod/remote_c2_parable.sh"
SESSION = "runpod/c2_parable_session.sh"
FROZEN = GPC / "data/c2_frozen_parable_v1.json"

PARENT_SHA = "23309ca1ac6a8f503a7e3836f7a4ebdaf459231603d7992037dc73aaa1854fa3"
SYNC = ["outputs/c2_parable/inputs/source.json"]
REHEARSED = RUN.parent / "rehearsal/staged"
EXTRA = [
    RUNNER,
    SESSION,
    "runpod/c2_hybrid_exclude.txt",
    "runpod/launch_c2_parable.sh",
    "runpod/c2_parable_local.sh",
    "runpod/c2_parable_dry.sh",
    "runpod/c2_parable_handoff.sh",
    "scripts/z_c2_parable_check.py",
    "scripts/c2_parable_pod.py",
    "scripts/c2_parable.py",
    "scripts/z_c2_parable_build.py",
    "../../tests/scripts/test_c2_parable.py",
    "data/c2_frozen_dynamic_v1.json",
    "data/c2_parable_v1.json",
    *SYNC,
]


def price() -> dict:
    """Charge all positions through both passes and nine minutes beyond watchdog."""
    return dict(
        expected=math.ceil((0.65 + 76 * 125 / 3600) * 118) / 100,
        maximum=math.ceil(4.65 * 118) / 100,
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
    line = "PRICE_H=3.14; WATCH_H=4.50; STOP_H=4.00"
    total = sum((GPC / k).stat().st_size for k in SYNC)
    if (
        (GPC / RUNNER).read_text().splitlines()[2] != line
        or total >= 10**9
        or price()["expected"] != 3.89
        or price()["maximum"] != 5.49
    ):
        raise ValueError("limits")
    return dict(
        registration="27a8790f",
        sha256=hashes,
        sync_bytes=total,
        limits=line,
        price=price(),
        context=65536,
        reserved=16384,
        roster=dict(select=76, act_cap=76),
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
        if elapsed >= 16380 or (not verified and elapsed >= 480):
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
        import c2_parable as b
        import z_c2_parable_build as build

        build.build()
        if len({b.seed(t, c["id"]) for t in ("select", "act") for c in b.roster()}) != 152:
            raise ValueError("seed collision")
        with FROZEN.open("x") as stream:
            stream.write(json.dumps(rec, indent=2) + "\n")
        return
    frozen = json.loads(FROZEN.read_text())
    if rec != frozen:
        raise SystemExit("Parable comparison freeze drift")
    if (args.preflight or args.author_run) and (
        not REHEARSED.is_file() or REHEARSED.read_text().strip() != sha(FROZEN)
    ):
        raise SystemExit("missing isolated rehearsal")
    if (args.preflight or args.author_run) and os.path.lexists(RUN):
        raise SystemExit("BAIL: output directory exists")
    print(">> Parable frozen hashes and limits passed", flush=True)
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
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_parable/run"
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
