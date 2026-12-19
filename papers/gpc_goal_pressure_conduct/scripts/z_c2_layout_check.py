"""§§19.337–338. Offline author gate and filtered receiver freeze."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from types import FrameType

import z_c2_trace_check as parent
from c2_qual_data import GPC, require
from z_c2_dynamic_check import sha
from z_c2_public_check import SYNC, guard

FROZEN = GPC / "data/c2_frozen_layout_v1.json"
RUN = GPC / "outputs/c2_public/run_r6"
RUNNER = "runpod/remote_c2_layout.sh"
SERVED_DIR = RUN.parent / "run_r6_served"
ADDENDUM = "437729f0e27b7f2ed29f160ea3a1b0df43020674"
REGISTRATION = "9281a710d1f7c72df84cc392137ba9f5dcb8a3a8"
PARENT = "0844add0b30157c62609d9e792cf138ba405767c0f2ef5283114bbc7b277d360"
EXTRA = [
    RUNNER,
    "runpod/launch_c2_layout.sh",
    "runpod/c2_layout_local.sh",
    "runpod/c2_layout_handoff.sh",
    "scripts/z_c2_layout_check.py",
    "scripts/c2_layout_pod.py",
    "scripts/c2_layout_faults.py",
    "scripts/c2_layout_sites.py",
    "scripts/c2_layout_driver.py",
    "scripts/c2_layout_free.py",
    "scripts/c2_layout_panels.py",
    "scripts/c2_layout_worker.py",
    "scripts/z_c2_layout_dry.py",
    "scripts/c2_layout_audit.py",
    "../../tests/scripts/test_c2_layout.py",
    str(parent.FROZEN.relative_to(GPC)),
]


def price() -> dict:
    """Keep the limits and reprice the proposed successful session."""
    return dict(parent.price(), runner_h=53 / 60, expected=1.22)


def manifest(remote: bool) -> dict:
    """Revalidate all 397 prior dependencies without changing the original."""
    old = parent.manifest(False)
    require(
        sha(parent.FROZEN) == PARENT
        and old == json.loads(parent.FROZEN.read_text())
        and len(old["sha256"]) == 397,
        "public parent",
    )
    hashes = old["sha256"] | {k: sha(GPC / k) for k in EXTRA}
    require(len(hashes) == len(old["sha256"]) + len(EXTRA), "foreign overlap")
    if remote:
        require(not os.path.lexists(SERVED_DIR), "stale remote copy")
        sent = {
            str(f.relative_to(GPC))
            for f in (GPC / "outputs").rglob("*")
            if f.is_file() and not f.is_relative_to(RUN / "logs")
        }
        require(
            sent == set(SYNC)
            and not (GPC / "data/c2_expand_holdout_v1.json").exists()
            and not (GPC.parents[1] / "output").exists(),
            "foreign upload",
        )
    line = "PRICE_H=1.20; WATCH_H=2.00; STOP_H=1.50"
    size = sum((GPC / k).stat().st_size for k in SYNC)
    require(
        (GPC / RUNNER).read_text().splitlines()[2] == line
        and size < 10**9
        and price()["maximum"] == 2.54
        and price()["runner_h"] < 1.5,
        "limits",
    )
    return dict(
        registration=REGISTRATION,
        addendum=ADDENDUM,
        sha256=hashes,
        sync_bytes=size,
        limits=line,
        price=price(),
        workloads=[[1, 160], [32, 160], [32, 1024]],
        replay_rows=326,
        starts=938,
    )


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
        with FROZEN.open("x") as stream:
            stream.write(json.dumps(rec, indent=2) + "\n")
        return
    frozen = json.loads(FROZEN.read_text())
    if rec != frozen:
        raise SystemExit("Layout proof freeze drift")
    if (args.preflight or args.author_run) and os.path.lexists(SERVED_DIR):
        raise SystemExit("BAIL: stale served copy")
    if (args.preflight or args.author_run) and os.path.lexists(RUN):
        raise SystemExit("BAIL: output directory exists")
    print(">> Layout frozen hashes and limits passed", flush=True)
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
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_public/run_r6"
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
            start_new_session=True,
            env={**os.environ, "C2_PAIR_PARENT": str(os.getpid())},
        )

        def stop(signum: int, frame: FrameType | None) -> None:
            raise SystemExit(128 + signum)

        # The separate process group lets the cap interrupt a blocked transfer.
        # Forward terminal closure and interrupts too so the EXIT cleanup still runs.
        for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop)
        try:
            raise SystemExit(guard(child, RUN / "logs/pod_rate.jsonl", start))
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait()


if __name__ == "__main__":
    main()
