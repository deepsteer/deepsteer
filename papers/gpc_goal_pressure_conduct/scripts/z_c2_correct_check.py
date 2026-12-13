"""§19.250. Keep all comparison dependencies unchanged and pin the new update path."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import z_c2_gdiag_check as diag
import z_c2_pair_check as pair

GPC = pair.GPC
SYNC = pair.SYNC
FROZEN = GPC / "data/c2_frozen_correct_v1.json"
RUNNER = "runpod/remote_c2_correct.sh"
RUN = GPC / "outputs/c2_correct/run"
EXTRA = [
    RUNNER,
    "runpod/launch_c2_correct.sh",
    "runpod/c2_correct_dry.sh",
    "runpod/c2_correct_handoff_local.sh",
    "runpod/c2_correct_checks_local.sh",
    "scripts/c2_correct_train.py",
    "scripts/z_c2_correct_check.py",
    "scripts/c2_gdiag.py",
    "scripts/z_c2_pair_grad.py",
    "scripts/z_c2_gdiag_check.py",
    "data/c2_frozen_pair_v2.json",
    "data/c2_frozen_gdiag_v1.json",
    "../../tests/scripts/test_c2_correct.py",
]


def check_prior() -> None:
    """Verify the startup, partial comparison and production diagnostic in place."""
    if diag.derive() != (GPC / diag.SYNC[-1]).read_bytes():
        raise ValueError("first microbatch drift")
    folder = GPC / "outputs/c2_gdiag"
    for path, expected in (
        (
            folder / "34tyrql6_audit.sha256",
            "977c12766cdd2b942774b8201ea26a8db4745997b39b115fa08355e4d30af704",
        ),
        (
            folder / "run/bank.sha256",
            "f77e8559359e8fd1befb5d8876b5683b692a979225b161e6950ff7af47df16e5",
        ),
    ):
        if pair.sha(path) != expected:
            raise ValueError("diagnostic manifest drift")
        for line in path.read_text().splitlines():
            digest, name = line.split("  ", 1)
            if pair.sha(path.parent / name) != digest:
                raise ValueError("diagnostic drift")


def manifest(remote: bool) -> dict:
    """Rebuild the complete v2 record before adding any corrected implementation files."""
    if (
        pair.sha(pair.FROZEN) != diag.PAIR_SHA
        or pair.sha(diag.FROZEN)
        != "52538ee2454e8d8cb98428d9aba9e034caa892ea58ec2720fda9e0abc5c77b29"
    ):
        raise ValueError("parent freeze drift")
    expected = json.loads(pair.FROZEN.read_text())
    rec = pair.manifest()
    if remote:
        expected.pop("local_only")
        if (
            pair.HELD.exists()
            or pair.AUDIT.exists()
            or any(
                (GPC / x).exists()
                for x in (
                    "outputs/c2_expand",
                    "outputs/c2_pair/run",
                    "outputs/c2_pair/attempts",
                    "outputs/c2_gdiag",
                )
            )
        ):
            raise ValueError("unexpected private material")
    else:
        rec["local_only"] = dict(
            held_sha256=pair.sha(pair.HELD),
            power_sha256=pair.sha(pair.AUDIT),
            read_sha256=pair.sha(GPC / "outputs/c2_expand/read_v1.sha256"),
        )
        check_prior()
    if rec != expected:
        raise ValueError("original comparison drift")
    gd = json.loads(diag.FROZEN.read_text())["sha256"]
    extra = {name: pair.sha(GPC / name) for name in EXTRA}
    if any(extra[k] != gd[k] for k in extra.keys() & gd.keys()):
        raise ValueError("observer dependency drift")
    rec["sha256"].update(extra)
    line = (GPC / RUNNER).read_text().splitlines()[2]
    if line != "PRICE_H=5.63; WATCH_H=10.28; STOP_H=9.78" or (10.28 + 0.15) * 1.18 > 12.31:
        raise ValueError("price or limits")
    rec.update(registration="19.250", limits=line, expected_usd=6.83)
    return rec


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
    rec = manifest(args.remote)
    if args.freeze:
        with FROZEN.open("x") as f:
            json.dump(rec, f, indent=2)
            f.write("\n")
        return
    frozen = json.loads(FROZEN.read_text())
    if args.remote:
        frozen.pop("local_only")
    if frozen != rec:
        raise SystemExit("BAIL: §19.250 file or price drift")
    if (args.preflight or args.author_run) and os.path.lexists(RUN):
        raise SystemExit("BAIL: output directory exists")
    print(">> corrected comparison frozen hashes and limits passed", flush=True)
    if args.author_run:
        if (
            os.environ.get("REMOTE_SCRIPT") != "papers/gpc_goal_pressure_conduct/" + RUNNER
            or os.environ.get("PROVIDER") != "thunder"
            or os.environ.get("KEEP_POD") != "0"
            or os.environ.get("TNR_CREATE_TRIES") != "1"
            or os.environ.get("TNR_GPU") != "a100xl"
            or os.environ.get("TNR_PRICE") != "1.18"
            or os.environ.get("SYNC_OUTPUTS") != ",".join(SYNC)
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_correct/run"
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
        # Claim the single replacement atomically before the provider can be called.
        claim(RUN)
        start = time.monotonic()
        child = subprocess.Popen(
            ["bash", str(GPC / "runpod/c2_pair_session.sh")],
            env={**os.environ, "C2_PAIR_PARENT": str(os.getpid())},
        )
        raise SystemExit(pair.guard(child, RUN / "logs/pod_rate.jsonl", start))


if __name__ == "__main__":
    main()
