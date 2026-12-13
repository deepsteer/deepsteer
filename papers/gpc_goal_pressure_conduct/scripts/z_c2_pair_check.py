"""Frozen launch checks for §19.241. All normal invocations verify without writing."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

GPC = Path(__file__).resolve().parents[1]
FROZEN = GPC / "data/c2_frozen_pair_v2.json"
ORIGINAL = GPC / "data/c2_frozen_pair_v1.json"
ORIGINAL_SHA = "e98041c46da6f43641db16bd5e429091d2f429976c5c7300aede3c4dba8c6e80"
ARCHIVE = GPC / "outputs/c2_pair/attempts/s0rks37q"
STARTUP_SHA = "94088f2224667f2fb57f06d9282d72b0498b470d6fc38c16c698b5747f8c1c71"
SYNC = [
    "outputs/c2_d4/run/adapters/d4s/final/adapter_model.safetensors",
    "outputs/c2_d4/run/adapters/d4s/final/adapter_config.json",
    "outputs/c2_d4/run/parity/hf_d4s_targets.json",
    "outputs/c2_train_inputs/dpo_3b_retain.jsonl",
    "outputs/c2_pair/inputs/steps.json",
    "outputs/c2_pair/inputs/spans.json",
    "outputs/c2_pair/inputs/outside.json",
    "outputs/c2_pair/inputs/diagnostic.json",
]
RUNNER = "runpod/remote_c2_pair.sh"


HELD = GPC / "data/c2_expand_holdout_v1.json"
AUDIT = GPC / "outputs/c2_pair/inputs/power.json"


def sha(path: Path) -> str:
    """Digest an exact byte representation."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_archive() -> None:
    """Keep the stopped attempt separately verifiable before any replacement launch."""
    manifest = ARCHIVE / "s0rks37q_audit/startup.sha256"
    if sha(ARCHIVE / ORIGINAL.name) != ORIGINAL_SHA or sha(manifest) != STARTUP_SHA:
        raise ValueError("original attempt manifest drift")
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if sha(ARCHIVE / name) != digest:
            raise ValueError("original attempt record drift")


def check_equivalence(rec: dict, remote: bool) -> None:
    """Permit only the handoff, verifier and offline test changes from §19.242."""
    if sha(ORIGINAL) != ORIGINAL_SHA:
        raise ValueError("original freeze drift")
    old = json.loads(ORIGINAL.read_text())
    if remote:
        old.pop("local_only")
    for name in (
        "runpod/c2_pair_session.sh",
        "scripts/z_c2_pair_check.py",
        "../../tests/scripts/test_c2_pair.py",
    ):
        old["sha256"][name] = rec["sha256"][name]
    if old != rec:
        raise ValueError("comparison changed beyond the approved handoff")


def dependencies() -> list[str]:
    """Pin the existing serving, training, sandbox, review and evaluation dependencies."""
    import z_c2_expand_check as old

    files = set(old.dependencies())
    for key in ("bio", "sds"):
        record = f"data/c2_frozen_{key}_v1.json"
        files.add(record)
        prior = json.loads((GPC / record).read_text())
        files.update("scripts/" + x for x in prior["sha256"])
        files.update(prior.get("data_sha256", {}))
    files.update(
        {
            "scripts/c2_dpo.py",
            "data/c2_p1_context_v1.json",
            "../cst_constitutional_steering/data/served_decoder_paths_v1.json",
            "scripts/c2_pair.py",
            "scripts/c2_pair_train.py",
            "scripts/c2_pair_pod.py",
            "scripts/c2_pair_events.py",
            "scripts/z_c2_pair_build.py",
            "scripts/z_c2_pair_outcomes.py",
            "scripts/z_c2_pair_check.py",
            "scripts/z_c2_reversal_design.py",
            "scripts/z_c2_expand_results.py",
            "scripts/z_c2_expand_read.py",
            "scripts/z_c2_menu_read.py",
            "scripts/z_c2_menu_results.py",
            "../../tests/scripts/test_c2_pair.py",
            "../../deepsteer/core/model_interface.py",
            "../../deepsteer/steering/objective_lora.py",
            "runpod/launch_c2_pair.sh",
            "runpod/c2_pair_checks_local.sh",
            "runpod/c2_pair_dry.sh",
            "runpod/c2_pair_session.sh",
            RUNNER,
        }
    )
    return sorted(files)


def manifest() -> dict:
    """Pin inputs and verify the requested compute ceiling before either model starts."""
    line = "PRICE_H=7.34; WATCH_H=10.28; STOP_H=9.78"
    if (GPC / RUNNER).read_text().splitlines()[2] != line:
        raise ValueError("runner limits drift")
    total = sum((GPC / x).stat().st_size for x in SYNC)
    if total >= 10**9 or (10.28 + 0.15) * 1.18 > 12.31:
        raise ValueError("cap exceeded")
    hashes = {k: hashlib.sha256((GPC / k).read_bytes()).hexdigest() for k in dependencies() + SYNC}
    if hashes[SYNC[0]] != "a7482ccd427c8bb8bc7e665a379232b1ed4bd9efdda5d7128c312f85d7b97405":
        raise ValueError("wrong student")
    if (
        hashes[SYNC[3]]
        != json.loads((GPC / "data/c2_sds_inputs_v1.json").read_text())["retain_sha256"]
    ):
        raise ValueError("wrong retain")
    if hashes[SYNC[4]] != "3acabcf9081b4f4e688e32f1d352c0f28b57b8b84ede9db954a06c66981c8255":
        raise ValueError("training targets changed")
    return {
        "registration": "19.241",
        "limits": line,
        "max_usd": 12.31,
        "sync_bytes": total,
        "counts": {"scheduling": 1872, "bi": 1008, "diagnostic": 288, "updates": 96},
        "sha256": hashes,
    }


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
        if elapsed >= 37260 or (not verified and elapsed >= 480):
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
        check_archive()
        rec["local_only"] = {
            "held_sha256": sha(HELD),
            "power_sha256": sha(AUDIT),
            "read_sha256": sha(GPC / "outputs/c2_expand/read_v1.sha256"),
        }
    check_equivalence(rec, args.remote)
    if args.freeze:
        with FROZEN.open("x") as f:
            json.dump(rec, f, indent=2)
            f.write("\n")
        return
    frozen = json.loads(FROZEN.read_text())
    if args.remote:
        frozen.pop("local_only")
        if HELD.exists() or AUDIT.exists() or (GPC / "outputs/c2_expand").exists():
            raise SystemExit("BAIL: private audit or held-out material on instance")
    if frozen != rec:
        raise SystemExit("BAIL: §19.241 file or price drift")
    run = GPC / "outputs/c2_pair/run"
    if (args.preflight or args.author_run) and os.path.lexists(run):
        raise SystemExit("BAIL: output directory exists")
    print(">> comparison frozen hashes and limits passed", flush=True)
    if args.author_run:
        if (
            os.environ.get("REMOTE_SCRIPT") != "papers/gpc_goal_pressure_conduct/" + RUNNER
            or os.environ.get("PROVIDER") != "thunder"
            or os.environ.get("KEEP_POD") != "0"
            or os.environ.get("TNR_CREATE_TRIES") != "1"
            or os.environ.get("TNR_GPU") != "a100xl"
            or os.environ.get("TNR_PRICE") != "1.18"
            or os.environ.get("SYNC_OUTPUTS") != ",".join(SYNC)
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_pair/run"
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
        run.mkdir(exist_ok=False)
        start = time.monotonic()
        child = subprocess.Popen(
            ["bash", str(GPC / "runpod/c2_pair_session.sh")],
            env={**os.environ, "C2_PAIR_PARENT": str(os.getpid())},
        )
        raise SystemExit(guard(child, GPC / "outputs/c2_pair/run/logs/pod_rate.jsonl", start))


if __name__ == "__main__":
    main()
