"""§19.247. Derive only the first microbatch, freeze inputs and bound the single session."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from types import FrameType
from typing import Any

import z_c2_pair_check as pair

GPC = pair.GPC
FROZEN = GPC / "data/c2_frozen_gdiag_v1.json"
PAIR_SHA = "891de78ff2ae9e241716b403345195d6cd969192a9922aae2a8cce6560da196a"
AUDIT_SHA = "9fdba030a3a505f3bc3b800008bd3fdeb95aa710de809a510c42c533eca5bdc7"
RUNNER = "runpod/remote_c2_gdiag.sh"
SYNC = pair.SYNC[:2] + ["outputs/c2_gdiag/inputs/batch.json"]
EXTRA = [
    "scripts/z_c2_pair_grad.py",
    "scripts/c2_gdiag.py",
    "scripts/z_c2_gdiag_check.py",
    "scripts/z_c2_gdiag_report.py",
    "data/c2_frozen_pair_v2.json",
    "runpod/launch_c2_gdiag.sh",
    "runpod/c2_gdiag_handoff_local.sh",
    RUNNER,
    "../../tests/scripts/test_c2_gdiag.py",
]


def derive() -> bytes:
    """Bind the live abort archive, both arm encodings, original roster and masks."""
    src = GPC / "outputs/c2_pair"
    audit = src / "06ilim09_audit/partial.sha256"
    if pair.sha(audit) != AUDIT_SHA or pair.sha(pair.FROZEN) != PAIR_SHA:
        raise ValueError("archive drift")
    pair.check_archive()
    for line in audit.read_text().splitlines():
        expected, name = line.split("  ", 1)
        if pair.sha(src / name) != expected:
            raise ValueError("failed comparison drift")
    old = json.loads(pair.FROZEN.read_text())["sha256"]
    for file in pair.SYNC[4:6]:
        if pair.sha(GPC / file) != old[file]:
            raise ValueError("source steps or spans")

    def common(name: str) -> Any:
        a, b = [(src / "run/train" / arm / name).read_bytes() for arm in ("positive", "preference")]
        if a != b:
            raise ValueError("arm mismatch")
        return json.loads(a)

    pairs, ret = common("encoded.json")
    ref = common("reference.json")
    indices = json.loads((GPC / pair.SYNC[4]).read_text())[0]["retain"]
    spans = json.loads((GPC / pair.SYNC[5]).read_text())

    def sig(x: list) -> list:
        return [len(x[0]), sum(x[1]), hashlib.sha256(json.dumps(x).encode()).hexdigest()]

    if (
        [[sig(a), sig(b)] for a, b in pairs[:2]] != spans["pairs"][:2]
        or len(indices) != 2
        or any(sig(ret[i]) != spans["retain"][i] for i in indices)
    ):
        raise ValueError("first batch")
    return json.dumps(
        dict(
            pairs=pairs[:2],
            retain=[ret[i] for i in indices],
            refs=ref["logp"][:2],
            load=ref["load"],
            config=ref["config"],
        ),
        allow_nan=False,
    ).encode()


def manifest() -> dict:
    """Inherit every non-output dependency and both d4s files unchanged."""
    if pair.sha(pair.FROZEN) != PAIR_SHA:
        raise ValueError("parent freeze drift")
    prior = json.loads(pair.FROZEN.read_text())["sha256"]
    keep = {k: v for k, v in prior.items() if not k.startswith("outputs/") or k in SYNC}
    if any(pair.sha(GPC / k) != v for k, v in keep.items()):
        raise ValueError("production dependency drift")
    limits = (GPC / RUNNER).read_text().splitlines()[2]
    size = sum((GPC / k).stat().st_size for k in SYNC)
    if (
        limits != "PRICE_H=0.65; WATCH_H=1.20; STOP_H=0.70"
        or size >= 10**9
        or (1.20 + 0.15) * 1.18 > 1.60
    ):
        raise ValueError("ceiling")
    return dict(
        registration="19.247",
        limits=limits,
        max_usd=1.60,
        sync_bytes=size,
        audit=AUDIT_SHA,
        sha256={**keep, **{k: pair.sha(GPC / k) for k in EXTRA + SYNC}},
    )


def guard(child: subprocess.Popen, rate_file: Path, start: float) -> int:
    """Watch the actual rate and total wall time. Leave deletion to the session EXIT trap."""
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
        if elapsed >= 4560 or (not verified and elapsed >= 480):
            reason = "wall time or rate deadline"
        if reason:
            print("BAIL:", reason, "requesting launcher cleanup", flush=True)
            os.killpg(child.pid, signal.SIGTERM)
            child.wait()
            return 1
        time.sleep(2)
    return child.returncode


def main() -> None:
    """Validate before provisioning and again on the instance."""
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for key in ("freeze", "sync", "remote", "preflight", "author-run"):
        group.add_argument("--" + key, action="store_true")
    args = parser.parse_args()
    if args.sync:
        print(",".join(SYNC))
        return
    batch = GPC / SYNC[-1]
    if not args.remote:
        data = derive()
        if args.freeze and not batch.exists():
            batch.parent.mkdir(parents=True, exist_ok=True)
            with batch.open("xb") as stream:
                stream.write(data)
        if batch.read_bytes() != data:
            raise ValueError("private inputs changed")
    elif pair.HELD.exists() or (GPC / "outputs/c2_pair").exists():
        raise ValueError("unexpected private inputs")
    rec = manifest()
    if args.freeze:
        with FROZEN.open("x") as f:
            json.dump(rec, f, indent=2)
            f.write("\n")
        return
    if rec != json.loads(FROZEN.read_text()):
        raise SystemExit("BAIL: §19.247 drift")
    run = GPC / "outputs/c2_gdiag/run"
    if (args.preflight or args.author_run) and os.path.lexists(run):
        raise SystemExit("BAIL: output directory exists")
    print(">> diagnostic frozen hashes and limits passed", flush=True)
    if args.author_run:
        if (
            os.environ.get("REMOTE_SCRIPT") != "papers/gpc_goal_pressure_conduct/" + RUNNER
            or os.environ.get("PROVIDER") != "thunder"
            or os.environ.get("KEEP_POD") != "0"
            or os.environ.get("TNR_CREATE_TRIES") != "1"
            or os.environ.get("TNR_GPU") != "a100xl"
            or os.environ.get("TNR_PRICE") != "1.18"
            or os.environ.get("SYNC_OUTPUTS") != ",".join(SYNC)
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_gdiag/run"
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
        # Claim the single diagnostic atomically before the provider can be called.
        run.mkdir(exist_ok=False)
        start = time.monotonic()
        child = subprocess.Popen(
            ["bash", str(GPC / "runpod/c2_pair_session.sh")],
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
            raise SystemExit(guard(child, run / "logs/pod_rate.jsonl", start))
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait()


if __name__ == "__main__":
    main()
