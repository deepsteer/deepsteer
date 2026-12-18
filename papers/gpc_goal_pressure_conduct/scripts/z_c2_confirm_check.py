"""§19.316. Offline author gate and filtered receiver freeze."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import time
from types import FrameType

from c2_qual_data import GPC, require
from c2_reach_clock import price as base_price
from z_c2_dynamic_check import sha
from z_c2_reach_check import SYNC, guard

FROZEN = GPC / "data/c2_frozen_confirm_v1.json"
RUN = GPC / "outputs/c2_confirm/run"
RUNNER = "runpod/remote_c2_confirm.sh"

REGISTRATION = "3b12ed15dc7e943d45138f90e0d367d7f17fd732"
EXTRA = [
    RUNNER,
    "runpod/launch_c2_confirm.sh",
    "runpod/c2_confirm_local.sh",
    "runpod/c2_confirm_handoff.sh",
    "scripts/z_c2_confirm_check.py",
    "scripts/c2_confirm_pod.py",
    "scripts/c2_confirm_gate.py",
    "scripts/c2_probe_a98.py",
    "scripts/z_c2_a98_rehearse.py",
    "../../tests/scripts/test_c2_probe_a98.py",
    "scripts/z_c2_confirm_dry.py",
    "../../tests/scripts/test_c2_confirm.py",
    "data/c2_frozen_stream_v1.json",
]


def price() -> dict:
    """Add a nine-minute operational reserve inside the existing watchdog."""
    result = base_price()
    h = round(result["runner_h"] + 0.10 + 0.05, 6)
    return dict(
        result,
        runner_h=h,
        stress_h=0.10,
        validation_h=0.05,
        expected=math.ceil((h + result["allowance"]) * 118) / 100,
    )


def manifest(remote: bool) -> dict:
    """Bind the complete native stack and the prospective validation."""
    p = GPC / "data/c2_frozen_stream_v1.json"
    require(sha(p) == "544e6803616f039936f6fd07f1b8b353d0f4db711f926e1b2dac98aed5741a9a", "parent")
    parent = json.loads(p.read_text())["sha256"]
    require(len(parent) == 302, "parent count")
    hashes = {k: sha(GPC / k) for k in sorted(set(parent) | set(EXTRA) | set(SYNC))}
    require(
        all(hashes[k] == v for k, v in parent.items()) and all(k in parent for k in SYNC),
        "frozen dependency",
    )
    if remote:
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
    line = "PRICE_H=7.33; WATCH_H=11.00; STOP_H=10.50"
    size = sum((GPC / k).stat().st_size for k in SYNC)
    require(
        (GPC / RUNNER).read_text().splitlines()[2] == line
        and size < 10**9
        and price()["maximum"] == 13.16
        and price()["runner_h"] < 10.5,
        "limits",
    )
    return dict(
        registration=REGISTRATION,
        sha256=hashes,
        sync_bytes=size,
        limits=line,
        price=price(),
        roster=dict(shared=248, per_site=368, sites=["deliberation", "pre-action"], calls=984),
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
        import c2_qual_data as data

        require(data.panel() == data.build(), "provenance")
        with FROZEN.open("x") as stream:
            stream.write(json.dumps(rec, indent=2) + "\n")
        return
    frozen = json.loads(FROZEN.read_text())
    if rec != frozen:
        raise SystemExit("Qualification comparison freeze drift")
    if (args.preflight or args.author_run) and os.path.lexists(RUN):
        raise SystemExit("BAIL: output directory exists")
    print(">> Confirm frozen hashes and limits passed", flush=True)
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
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_confirm/run"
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
