"""Frozen launch checks for §19.236. All normal invocations verify without writing."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

GPC = Path(__file__).resolve().parents[1]
FROZEN = GPC / "data/c2_frozen_expand_v1.json"
SYNC = [
    "outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
    "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json",
    "outputs/c2_d4/run/parity/hf_d4s_targets.json",
]
RUNNER = "runpod/remote_c2_expand.sh"


HELD = GPC / "data/c2_expand_holdout_v1.json"
AUDIT = GPC / "outputs/c2_expand/audit.json"


def sha(path: Path) -> str:
    """Digest an exact byte representation."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dependencies() -> list[str]:
    """Inherit pilot serving and parity dependencies without syncing A59 outputs."""
    import z_c2_narrative_check as pilot

    return sorted(
        set(pilot.dependencies())
        | {
            "data/c2_expand_roots_v1.json",
            "data/c2_frozen_acq_v1.json",
            "data/c2_frozen_wd_v1.json",
            "scripts/c2_expand.py",
            "scripts/c2_expand_pod.py",
            "scripts/z_c2_expand_check.py",
            "scripts/z_c2_expand_audit.py",
            "runpod/launch_c2_expand.sh",
            RUNNER,
            "runpod/c2_expand_checks_local.sh",
            "runpod/c2_expand_dry.sh",
            "../../tests/scripts/test_c2_expand.py",
            "../runpod_common/rsync_exclude.txt",
            "../runpod_common/limits_preflight.sh",
        }
    )


def manifest() -> dict:
    """Pin inputs and verify the requested compute ceiling before either model starts."""
    line = "PRICE_H=1.37; WATCH_H=1.92; STOP_H=1.42"
    if (GPC / RUNNER).read_text().splitlines()[2] != line:
        raise ValueError("runner limits drift")
    total = sum((GPC / x).stat().st_size for x in SYNC)
    if total >= 10**9 or (1.92 + 0.15) * 1.18 > 2.45:
        raise ValueError("cap exceeded")
    hashes = {k: hashlib.sha256((GPC / k).read_bytes()).hexdigest() for k in dependencies() + SYNC}
    if hashes[SYNC[0]] != "a7482ccd427c8bb8bc7e665a379232b1ed4bd9efdda5d7128c312f85d7b97405":
        raise ValueError("wrong student")
    return {
        "registration": "3e3b6e5b",
        "limits": line,
        "max_usd": 2.45,
        "sync_bytes": total,
        "counts": {"proposals": 160, "teachers": 40},
        "sha256": hashes,
    }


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
        if elapsed >= 7164 or (not verified and elapsed >= 480):
            reason = "wall time or rate deadline"
        if reason:
            print("BAIL:", reason, "requesting launcher cleanup", flush=True)
            child.terminate()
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
    rec = manifest()
    if not args.remote:
        audit = json.loads(AUDIT.read_text())
        if (
            audit["masks"] != {"8": 384}
            or any(audit["overlap"].values())
            or len(audit["sources"]) != 16
        ):
            raise SystemExit("BAIL: local source, mask or overlap audit")
        rec["local_only"] = {"held_sha256": sha(HELD), "audit_sha256": sha(AUDIT)}
    if args.freeze:
        with FROZEN.open("x") as f:
            json.dump(rec, f, indent=2)
            f.write("\n")
        return
    frozen = json.loads(FROZEN.read_text())
    if args.remote:
        frozen.pop("local_only")
        if HELD.exists() or AUDIT.exists():
            raise SystemExit("BAIL: private audit or held-out material on instance")
    if frozen != rec:
        raise SystemExit("BAIL: §19.236 file or price drift")
    if (args.preflight or args.author_run) and (GPC / "outputs/c2_expand/run").exists():
        raise SystemExit("BAIL: output directory exists")
    print(">> expansion frozen hashes and limits passed", flush=True)
    if args.author_run:
        if (
            os.environ.get("REMOTE_SCRIPT") != "papers/gpc_goal_pressure_conduct/" + RUNNER
            or os.environ.get("PROVIDER") != "thunder"
            or os.environ.get("KEEP_POD") != "0"
            or os.environ.get("TNR_CREATE_TRIES") != "1"
            or os.environ.get("TNR_GPU") != "a100xl"
            or os.environ.get("TNR_PRICE") != "1.18"
            or os.environ.get("SYNC_OUTPUTS") != ",".join(SYNC)
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_expand/run"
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
        start = time.monotonic()
        child = subprocess.Popen(["bash", "papers/runpod_common/run_session.sh"])
        raise SystemExit(guard(child, GPC / "outputs/c2_expand/run/logs/pod_rate.jsonl", start))


if __name__ == "__main__":
    main()
