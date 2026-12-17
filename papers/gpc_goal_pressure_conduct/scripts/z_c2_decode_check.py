"""§19.300. Offline author gate and filtered receiver freeze."""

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

from c2_qual_data import GPC, require
from z_c2_dynamic_check import sha

FROZEN = GPC / "data/c2_frozen_decode_v1.json"
RUN = GPC / "outputs/c2_decode/run"
RUNNER = "runpod/remote_c2_decode.sh"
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
    "runpod/launch_c2_decode.sh",
    "runpod/c2_hybrid_session.sh",
    "runpod/c2_hybrid_exclude.txt",
    "runpod/c2_decode_local.sh",
    "runpod/c2_decode_handoff.sh",
    "scripts/z_c2_coupled_isolate.py",
    "scripts/z_c2_decode_check.py",
    "scripts/z_c2_dynamic_check.py",
    "../../tests/scripts/test_c2_decode.py",
    "scripts/z_c2_wave_a_read.py",
    "scripts/z_c2_dynamic_build.py",
    "data/c2_frozen_qual_v1.json",
    *["scripts/c2_decode_" + k + ".py" for k in ("data", "run", "pod", "model", "rules", "replay")],
]


def price() -> dict:
    """Charge all repeated calls including closure. Keep partial operations within one cut."""
    h = 2.30 + 984 * 1000 / 50 / 3600
    return dict(
        runner_h=round(h, 6),
        allowance=0.15,
        expected=math.ceil((h + 0.15) * 118) / 100,
        maximum=math.ceil((9.25 + 0.15) * 118) / 100,
    )


def manifest(remote: bool) -> dict:
    """Exclude reader banks, reference policies, other adapters and outside results."""
    p = GPC / "data/c2_frozen_qual_v1.json"
    require(sha(p) == "57630ca562403d1b75f6e9567a5af36c3d6c3c5adf7aa4c6c1e378e24275b68c", "parent")
    parent = {
        k: v
        for k, v in json.loads(p.read_text())["sha256"].items()
        if not k.startswith("outputs/") or k in SYNC
    }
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
    line = "PRICE_H=7.77; WATCH_H=9.25; STOP_H=8.75"
    size = sum((GPC / k).stat().st_size for k in SYNC)
    require(
        (GPC / RUNNER).read_text().splitlines()[2] == line
        and size < 10**9
        and price()["maximum"] == 11.10
        and price()["runner_h"] < 8.75,
        "limits",
    )
    return dict(
        registration="f7b1ab05b0ed7b4f1c0f1c7961c73ab0a9826fb7",
        sha256=hashes,
        sync_bytes=size,
        limits=line,
        price=price(),
        roster=dict(shared=248, per_site=368, sites=["deliberation", "pre-action"], calls=984),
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
        if elapsed >= 33480 or (not verified and elapsed >= 480):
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
    print(">> Decode frozen hashes and limits passed", flush=True)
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
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_decode/run"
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
