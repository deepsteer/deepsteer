"""Frozen launch checks for §19.266. All normal invocations verify without writing."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

GPC = Path(__file__).resolve().parents[1]
FROZEN = GPC / "data/c2_frozen_wave_b_v1.json"
SYNC = [
    "outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
    "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json",
    "outputs/c2_d4/run/parity/hf_d4s_targets.json",
    "outputs/c2_train_inputs/dpo_3b_retain.jsonl",
    "outputs/c2_wave_b/inputs/steps.json",
    "outputs/c2_wave_b/inputs/spans.json",
]
RUNNER = "runpod/remote_c2_wave_b.sh"


HELD = GPC / "data/c2_expand_holdout_v1.json"
AUDIT = GPC / "outputs/c2_wave_b/audit.json"


def sha(path: Path) -> str:
    """Digest an exact byte representation."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest() -> dict:
    """Retain the old production pins and bind this collection, controls and handoff."""
    line = "PRICE_H=1.54; WATCH_H=3.80; STOP_H=3.30"
    if (GPC / RUNNER).read_text().splitlines()[2] != line or (3.80 + 0.15) * 1.18 > 4.67:
        raise ValueError("limits")
    base = {}
    for name, h in [
        ("wave_a", "5faef6efe22467782031946ee1215dd578f4dbead6fd84e30e6c6a4ebaa170aa"),
        ("correct", "aec78a922916560cab9980b02a0eff6174c00d420d81d2e157152c90b8a4bbec"),
    ]:
        path = GPC / "data" / f"c2_frozen_{name}_v1.json"
        if sha(path) != h:
            raise ValueError("parent drift")
        for k, v in json.loads(path.read_text())["sha256"].items():
            if k.startswith("outputs/") and k not in SYNC:
                continue
            if base.setdefault(k, v) != v:
                raise ValueError("incompatible parents")
    added = [
        "scripts/c2_wave_b_pod.py",
        "scripts/c2_wave_b_train.py",
        "scripts/z_c2_wave_b_build.py",
        "scripts/z_c2_wave_b_check.py",
        "scripts/z_c2_wave_b_resume.py",
        "scripts/z_c2_wave_a_successor.py",
        "scripts/z_c2_wave_a_results.py",
        "scripts/z_c2_wave_a_read.py",
        "runpod/launch_c2_wave_b.sh",
        RUNNER,
        "runpod/c2_wave_b_dry.sh",
        "runpod/c2_wave_b_handoff_local.sh",
        "../../tests/scripts/test_c2_wave_b.py",
    ]
    hashes = {k: sha(GPC / k) for k in sorted(set(base) | set(added) | set(SYNC))}
    if any(hashes[k] != v for k, v in base.items()):
        raise ValueError("historical dependency drift")
    total = sum((GPC / f).stat().st_size for f in SYNC)
    if not 130519517 < total < 1024**3:
        raise ValueError("unexpected sync")
    return dict(
        registration="4749430a",
        sha256=hashes,
        sync_bytes=total,
        limits=line,
        maximum=4.67,
        updates=32,
        student_paths=128,
        student_turn_cap=256,
        teacher_cap=64,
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
        if elapsed >= 13860 or (not verified and elapsed >= 480):
            reason = "wall time or rate deadline"
        if reason:
            print("BAIL:", reason, "requesting launcher cleanup", flush=True)
            child.terminate()
            child.wait()
            return 1
        time.sleep(2)
    return child.returncode


def claim(run: Path) -> None:
    """Atomically claim the dedicated path without modifying historical runs."""
    run.mkdir(parents=True, exist_ok=False)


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
    rec = manifest()
    if args.remote:
        if (
            HELD.exists()
            or AUDIT.exists()
            or (GPC / "outputs/c2_wave_a").exists()
            or (GPC / "outputs/c2_pair").exists()
        ):
            raise SystemExit("private input on instance")
    else:
        a = json.loads(AUDIT.read_text())
        if (
            a["states"] != 96
            or len(a["audit"]["sources"]) != 16
            or a["seed_count"] != 320
            or a["successor"] != "192e31d62340654677e9ad7adc5a65a0663d8c98d159bbd519fba850b9a2816a"
            or any(a["overlap"].values())
            or a["audit"]["masks"] != {"9": 410}
        ):
            raise SystemExit("local audit failed")
        rec["local_only"] = dict(audit=sha(AUDIT), held=sha(HELD))
    if args.freeze:
        with FROZEN.open("x") as stream:
            stream.write(json.dumps(rec, indent=2) + "\n")
        return
    frozen = json.loads(FROZEN.read_text())
    if args.remote:
        frozen.pop("local_only")
    if rec != frozen:
        raise SystemExit("Wave B freeze drift")
    RUN = GPC / "outputs/c2_wave_b/run"
    if (args.preflight or args.author_run) and os.path.lexists(RUN):
        raise SystemExit("BAIL: output directory exists")
    print(">> Wave B frozen hashes and limits passed", flush=True)
    if args.author_run:
        if (
            os.environ.get("REMOTE_SCRIPT") != "papers/gpc_goal_pressure_conduct/" + RUNNER
            or os.environ.get("PROVIDER") != "thunder"
            or os.environ.get("KEEP_POD") != "0"
            or os.environ.get("TNR_CREATE_TRIES") != "1"
            or os.environ.get("TNR_GPU") != "a100xl"
            or os.environ.get("TNR_VCPUS") != "8"
            or os.environ.get("TNR_TEMPLATE") != "base"
            or os.environ.get("DISK_GB") != "400"
            or os.environ.get("TNR_PRICE") != "1.18"
            or os.environ.get("SYNC_OUTPUTS") != ",".join(SYNC)
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_wave_b/run"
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
        claim(RUN)
        start = time.monotonic()
        child = subprocess.Popen(
            ["bash", str(GPC / "runpod/c2_pair_session.sh")],
            env={**os.environ, "C2_PAIR_PARENT": str(os.getpid())},
        )
        raise SystemExit(guard(child, RUN / "logs/pod_rate.jsonl", start))


if __name__ == "__main__":
    main()
