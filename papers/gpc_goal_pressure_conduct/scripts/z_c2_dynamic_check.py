"""§19.285. Stdlib-only freeze for both sides of the filtered Thunder handoff."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

GPC = Path(__file__).resolve().parents[1]
RUN = GPC / "outputs/c2_dynamic/run"
RUNNER = "runpod/remote_c2_dynamic.sh"
SESSION = "runpod/c2_coupled_r1_session.sh"
FROZEN = GPC / "data/c2_frozen_dynamic_v1.json"
SYNC = [
    f"outputs/{bank}/run/{file}"
    for bank, tag in (("c2_d4", "d4s"), ("c2_wave_b", "waveb"))
    for file in (
        f"adapters/{tag}/final/adapter_model.safetensors",
        f"adapters/{tag}/final/adapter_config.json",
        f"parity/hf_{tag}_targets.json",
    )
] + ["outputs/c2_dynamic/inputs/cases.json", "outputs/c2_dynamic/inputs/source.json"]
EXTRA = [
    RUNNER,
    SESSION,
    "runpod/c2_coupled_r1_exclude.txt",
    "runpod/launch_c2_dynamic.sh",
    "runpod/c2_dynamic_handoff.sh",
    "runpod/c2_dynamic_local.sh",
    "runpod/c2_dynamic_dry.sh",
    "scripts/z_c2_coupled_isolate.py",
    "scripts/z_c2_dynamic_build.py",
    "scripts/z_c2_dynamic_check.py",
    "scripts/c2_dynamic.py",
    "scripts/c2_dynamic_pod.py",
    "scripts/c2_dynamic_serve.py",
    "../../tests/scripts/test_c2_dynamic.py",
    "../../tests/scripts/test_c2_pair.py",
    "../../deepsteer/constitutions/tenets.py",
    "../../deepsteer/constitutions/documents.py",
    "../st_live_reference/constitutions.yaml",
    "../cst_constitutional_steering/data/tenets_C_anth_v2.json",
    *[
        "../../deepsteer/datasets/corpora/" + n + ".py"
        for n in ("__init__", "general", "declarative", "gutenberg")
    ],
]


def sha(path: Path) -> str:
    """Hash one exact regular file."""
    if path.is_symlink():
        raise ValueError("symlink in payload")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def price() -> dict:
    """Keep the operating budget separate from the external allowance."""
    hours = 0.65 + 0.4 + 0.16 + 78 * 2200 / 3600 * (1 / 55 + 1 / 85)
    return dict(
        runner_h=round(hours, 6),
        allowance_h=0.15,
        rate=1.18,
        expected=math.ceil((hours + 0.15) * 118) / 100,
        maximum=math.ceil((4 + 0.15) * 118) / 100,
    )


def manifest(remote: bool) -> dict:
    """Require both parent freezes, exact redacted inputs and no other uploaded bank."""
    known = {}
    for name, seal in (
        ("wave_a", "5faef6efe22467782031946ee1215dd578f4dbead6fd84e30e6c6a4ebaa170aa"),
        ("direct", "ee0f4274a2eeba6823029e319a83f1acdab83512471429625bfe039f22d3cc38"),
    ):
        path = f"data/c2_frozen_{name}_v1.json"
        known[path] = seal
        for k, v in json.loads((GPC / path).read_text())["sha256"].items():
            if not k.startswith("outputs/") or k in SYNC:
                if known.setdefault(k, v) != v:
                    raise ValueError("parent conflict")
    hashes = {k: sha(GPC / k) for k in sorted(set(known) | set(EXTRA) | set(SYNC))}
    if any(hashes[k] != v for k, v in known.items()):
        raise ValueError("parent dependency")
    if remote:
        actual = {
            str(p.relative_to(GPC))
            for p in (GPC / "outputs").rglob("*")
            if p.is_file() and not p.is_relative_to(RUN / "logs")
        }
        if actual != set(SYNC) or (GPC / "data/c2_expand_holdout_v1.json").exists():
            raise ValueError("unapproved upload")
    line = "PRICE_H=2.64; WATCH_H=4.00; STOP_H=3.50"
    total = sum((GPC / k).stat().st_size for k in SYNC)
    if (
        (GPC / RUNNER).read_text().splitlines()[2] != line
        or total >= 10**9
        or price()["expected"] != 3.29
        or price()["maximum"] != 4.90
    ):
        raise ValueError("limits")
    return dict(
        registration="97172fa4",
        sha256=hashes,
        sync_bytes=total,
        limits=line,
        price=price(),
        context=65536,
        reserved=16384,
        roster=dict(draft=78, diagnostic=52, select=78, act_cap=78),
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
        if elapsed >= 14580 or (not verified and elapsed >= 480):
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
        import z_c2_dynamic_build as build

        build.build()
        with FROZEN.open("x") as stream:
            stream.write(json.dumps(rec, indent=2) + "\n")
        return
    frozen = json.loads(FROZEN.read_text())
    if rec != frozen:
        raise SystemExit("Dynamic comparison freeze drift")
    if (args.preflight or args.author_run) and os.path.lexists(RUN):
        raise SystemExit("BAIL: output directory exists")
    print(">> Dynamic frozen hashes and limits passed", flush=True)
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
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_dynamic/run"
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
            ["bash", str(GPC / "runpod/c2_coupled_r1_session.sh")],
            env={**os.environ, "C2_PAIR_PARENT": str(os.getpid())},
        )
        raise SystemExit(guard(child, RUN / "logs/pod_rate.jsonl", start))


if __name__ == "__main__":
    main()
