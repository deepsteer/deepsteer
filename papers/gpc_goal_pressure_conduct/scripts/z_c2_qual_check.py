"""§19.297. Offline author gate and filtered receiver freeze."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path
from types import FrameType

from c2_qual_data import GPC, HOME, require
from z_c2_dynamic_check import sha

FROZEN = GPC / "data/c2_frozen_qual_v1.json"
RUN = HOME / "run"
RUNNER = "runpod/remote_c2_qual.sh"
SYNC = [
    "outputs/c2_wave_b/run/" + v
    for v in (
        "adapters/waveb/final/adapter_model.safetensors",
        "adapters/waveb/final/adapter_config.json",
        "parity/hf_waveb_targets.json",
    )
] + ["outputs/c2_qual/panel.json"]
EXTRA = [
    RUNNER,
    "runpod/launch_c2_qual.sh",
    "runpod/c2_hybrid_session.sh",
    "runpod/c2_hybrid_exclude.txt",
    "runpod/c2_qual_local.sh",
    "runpod/c2_qual_handoff.sh",
    "scripts/z_c2_coupled_isolate.py",
    "scripts/z_c2_qual_check.py",
    "scripts/z_c2_dynamic_check.py",
    "../../tests/scripts/test_c2_qual.py",
    "scripts/z_c2_wave_a_read.py",
    "scripts/z_c2_dynamic_build.py",
    "data/c2_frozen_dynamic_v1.json",
    *["scripts/c2_qual_" + k + ".py" for k in ("tools", "data", "free", "pod", "model", "checks")],
]


def price() -> dict:
    """Charge all repeated calls including closure. Keep partial operations within one cut."""
    h = 0.75 + 352 * 1000 / 80 / 3600
    return dict(
        runner_h=round(h, 6),
        allowance=0.15,
        expected=math.ceil((h + 0.15) * 118) / 100,
        maximum=math.ceil((3 + 0.15) * 118) / 100,
    )


def manifest(remote: bool) -> dict:
    """Exclude reader banks, reference policies, other adapters and outside results."""
    p = GPC / "data/c2_frozen_dynamic_v1.json"
    require(sha(p) == "23309ca1ac6a8f503a7e3836f7a4ebdaf459231603d7992037dc73aaa1854fa3", "parent")
    parent = {
        k: v
        for k, v in json.loads(p.read_text())["sha256"].items()
        if not k.startswith("outputs/") or k in SYNC
    }
    hashes = {k: sha(GPC / k) for k in sorted(set(parent) | set(EXTRA) | set(SYNC))}
    require(
        all(hashes[k] == v for k, v in parent.items()) and all(k in parent for k in SYNC[:3]),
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
    line = "PRICE_H=2.00; WATCH_H=3.00; STOP_H=2.50"
    size = sum((GPC / k).stat().st_size for k in SYNC)
    require(
        (GPC / RUNNER).read_text().splitlines()[2] == line
        and size < 10**9
        and price()["maximum"] == 3.72
        and price()["runner_h"] < 2.5,
        "limits",
    )
    return dict(
        registration="9be5c925dc2bfb42ef87b9020a8b90fa815e916a",
        sha256=hashes,
        sync_bytes=size,
        limits=line,
        price=price(),
        roster=dict(states=[52, 64], story=192, tools=128, extra=32),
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
        if elapsed >= 10980 or (not verified and elapsed >= 480):
            reason = "wall time or rate deadline"
        if reason:
            print("BAIL:", reason, "requesting launcher cleanup", flush=True)
            os.killpg(child.pid, signal.SIGTERM)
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
    print(">> Qualification frozen hashes and limits passed", flush=True)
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
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_qual/run"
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
