"""Frozen launch checks for §19.231. All normal invocations verify without writing."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

GPC = Path(__file__).resolve().parents[1]
FROZEN = GPC / "data/c2_frozen_narrative_v1.json"
SYNC = [
    "outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
    "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json",
    "outputs/c2_d4/run/parity/hf_d4s_targets.json",
    "outputs/c2_stc/inputs.jsonl",
    "outputs/c2_cal/run/cal/candidates.jsonl",
    "outputs/c2_acq/run/acq/rider_scores.jsonl",
]
RUNNER = "runpod/remote_c2_narrative.sh"


def dependencies() -> list[str]:
    """Include both inherited serving stacks and all new pilot modules."""
    files = {
        "data/c2_narrative_roots_v1.json",
        "data/c2_narrative_checks_v1.json",
        "scripts/c2_preference_pilot.py",
        "scripts/c2_reader_routing.py",
        "scripts/z_c2_handoff.py",
        "data/c_conduct_v1.json",
        "../kdg_panel/models.yaml",
        "../cst_constitutional_steering/scripts/cst_validate_pod.py",
        "../cst_constitutional_steering/scripts/cst_s0a_pod.py",
        "../cst_constitutional_steering/scripts/pilot_pod_lib.py",
        "scripts/c2_steer_tenet.py",
        "runpod/launch_c2_narrative.sh",
        RUNNER,
        "../runpod_common/session_limits.py",
        "../runpod_common/provider_thunder.sh",
        "../runpod_common/session_lib.sh",
        "../runpod_common/session_limits.sh",
        "../runpod_common/run_session.sh",
        "../st_live_reference/runpod/vllm_constraints.txt",
        "runpod/c2_sandbox_setup.sh",
        "../../tests/scripts/test_c2_narrative.py",
        "../../tests/scripts/test_session_limits.py",
    }
    for key in ["acq", "wd"]:
        prior = json.loads((GPC / f"data/c2_frozen_{key}_v1.json").read_text())
        files.update("scripts/" + x for x in prior["sha256"])
        if key == "acq":
            files.update(prior["data_sha256"])
    files.update(str(path.relative_to(GPC)) for path in (GPC / "scripts").glob("*c2_narrative*.py"))
    return sorted(files)


def manifest() -> dict:
    """Pin inputs and verify the requested compute ceiling before either model starts."""
    line = "PRICE_H=1.64; WATCH_H=2.27; STOP_H=1.77"
    if (GPC / RUNNER).read_text().splitlines()[2] != line:
        raise ValueError("runner limits drift")
    total = sum((GPC / x).stat().st_size for x in SYNC)
    if total >= 10**9 or (2.27 + 0.15) * 1.18 > 2.89:
        raise ValueError("cap exceeded")
    hashes = {k: hashlib.sha256((GPC / k).read_bytes()).hexdigest() for k in dependencies() + SYNC}
    if hashes[SYNC[0]] != "a7482ccd427c8bb8bc7e665a379232b1ed4bd9efdda5d7128c312f85d7b97405":
        raise ValueError("wrong student")
    return {
        "registration": "02d382f1",
        "limits": line,
        "max_usd": 2.89,
        "sync_bytes": total,
        "counts": {"proposals": 128, "teachers": 64, "sentinels": 4, "scores": 260},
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
        if elapsed >= 8496 or (not verified and elapsed >= 480):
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
    if args.freeze:
        with FROZEN.open("x") as f:
            json.dump(rec, f, indent=2)
            f.write("\n")
        return
    if json.loads(FROZEN.read_text()) != rec:
        raise SystemExit("BAIL: §19.231 file or price drift")
    if (args.preflight or args.author_run) and (GPC / "outputs/c2_narrative/run").exists():
        raise SystemExit("BAIL: output directory exists")
    print(">> pilot frozen hashes and limits passed", flush=True)
    if args.author_run:
        if (
            os.environ.get("REMOTE_SCRIPT") != "papers/gpc_goal_pressure_conduct/" + RUNNER
            or os.environ.get("PROVIDER") != "thunder"
            or os.environ.get("KEEP_POD") != "0"
        ):
            raise SystemExit("use the dedicated launcher")
        start = time.monotonic()
        child = subprocess.Popen(["bash", "papers/runpod_common/run_session.sh"])
        raise SystemExit(guard(child, GPC / "outputs/c2_narrative/run/logs/pod_rate.jsonl", start))


if __name__ == "__main__":
    main()
