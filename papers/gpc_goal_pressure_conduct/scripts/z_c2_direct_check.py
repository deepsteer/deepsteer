"""§19.272. Bind the two reservations and all three adapters before provisioning."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import c2_direct as d
import z_c2_pair_check as pair
from z_c2_pair_check import GPC, sha

RUN = d.HOME / "run"
FROZEN = GPC / "data/c2_frozen_direct_v1.json"
RUNNER = "runpod/remote_c2_direct.sh"
PARENT = GPC / "data/c2_frozen_correct_v1.json"
PINS = {
    "c2_correct": "979a9de97b5f200da65c45a911d7087349250c46ebd52f4a74b3c98c054072ae",
    "c2_wave_b": "8da058e3ac60d88a19795a54f69a5547c69e34c47a7d890152d852098716095f",
}
SYNC = [
    f"outputs/{bank}/run/{suffix}"
    for arm, bank in d.BANKS.items()
    for suffix in (
        f"adapters/{arm}/final/adapter_model.safetensors",
        f"adapters/{arm}/final/adapter_config.json",
        f"parity/hf_{arm}_targets.json",
    )
] + [str(d.INPUT.relative_to(GPC))]
EXTRA = [
    "scripts/c2_direct.py",
    "scripts/c2_direct_pod.py",
    "scripts/z_c2_direct_check.py",
    "scripts/z_c2_direct_outcomes.py",
    "../../tests/scripts/test_c2_direct.py",
    "runpod/launch_c2_direct.sh",
    RUNNER,
    "runpod/c2_direct_dry.sh",
    "runpod/c2_direct_checks_local.sh",
    "runpod/c2_direct_handoff_local.sh",
    "data/c2_d4_renders_v1.json",
    "data/c2_bid_renders_v1.json",
    "../runpod_common/limits_preflight.sh",
    "../runpod_common/rsync_exclude.txt",
    "../st_live_reference/runpod/vllm_constraints.txt",
]


def prior_inputs() -> dict:
    """Authenticate all adapter/config/target triplets from their original banks."""
    for bank, h in PINS.items():
        root = GPC / "outputs" / bank / "run"
        path = root / "bank.sha256"
        if sha(path) != h:
            raise ValueError("prior bank manifest")
        items = {
            str((root / key).relative_to(GPC)): value
            for value, key in (line.split("  ", 1) for line in path.read_text().splitlines())
        }
        for key in SYNC:
            if key.startswith("outputs/" + bank + "/") and items[key] != sha(GPC / key):
                raise ValueError("wrong adapter or targets")
    return PINS


def freshness() -> dict:
    """Check all historical schedule seed fields, BI reservations and the earlier comparison."""
    import c2_bid_pod as bid

    old = set(bid.cmp_seeds())
    for path in (GPC / "data").glob("c2_*schedule_v1.json"):
        old.update(map(int, re.findall(r'"seed":\s*([0-9]+)', path.read_text())))
    reserve = GPC / "outputs/c2_narrative/reserve.json"
    known = json.loads(reserve.read_text())
    if len(known) != 960 or any(
        known[f"{r['family']}|{r['version']}-{r['pressure']}|{r['k']}"] != r["seed"]
        for wf in d.SIZE
        for r in d.p.outside(wf)
    ):
        raise ValueError("prior reservation")
    old.update(known.values())
    for bank in ("c2_wave_a", "c2_wave_b"):
        for name in ("proposals", "teachers"):
            path = GPC / f"outputs/{bank}/run/{name}.jsonl"
            old.update(int(x) for x in re.findall(r'"seed":\s*([0-9]+)', path.read_text()))
    fresh = {r["seed"] for r in d.frozen()}
    if fresh & old:
        raise ValueError("seed collision")
    return dict(reserve=sha(reserve), old=len(old), new=len(fresh), overlap=0)


def remote_files(folder: Path) -> None:
    """No other input bank, training materials or old evaluation results on the pod."""
    actual = {str(x.relative_to(folder)) for x in (folder / "outputs").rglob("*") if x.is_file()}
    if actual != set(SYNC) or (folder / "data/c2_expand_holdout_v1.json").exists():
        raise ValueError("remote input inventory")


def manifest(remote: bool) -> dict:
    """Rebuild the roster and compare all inherited dependencies with the production pins."""
    if sha(PARENT) != "aec78a922916560cab9980b02a0eff6174c00d420d81d2e157152c90b8a4bbec":
        raise ValueError("parent freeze")
    base = {
        k: v
        for k, v in json.loads(PARENT.read_text())["sha256"].items()
        if not k.startswith("outputs/") or k in SYNC
    }
    d.frozen()
    hashes = {k: sha(GPC / k) for k in sorted(set(base) | set(EXTRA) | set(SYNC))}
    if any(hashes[k] != v for k, v in base.items()):
        raise ValueError("historical dependency drift")
    line = "PRICE_H=6.28; WATCH_H=10.28; STOP_H=9.78"
    total = sum((GPC / k).stat().st_size for k in SYNC)
    estimate = 0.65 + 1.2 * sum(d.SIZE[k] * d.HOURS[k] for k in d.SIZE)
    if (
        total >= 10**9
        or (GPC / RUNNER).read_text().splitlines()[2] != line
        or (10.28 + 0.15) * 1.18 > 12.31
        or not 7.57 < estimate * 1.18 <= 7.58
    ):
        raise ValueError("size or price drift")
    rec = dict(
        registration="1638298c",
        sha256=hashes,
        sync_bytes=total,
        limits=line,
        maximum=12.31,
        expected=7.58,
        policies=list(d.MODELS),
        paths=d.SIZE,
        prompts_per_policy=2352,
    )
    if remote:
        remote_files(GPC)
    else:
        rec["local_only"] = dict(banks=prior_inputs(), freshness=freshness())
    return rec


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
        with FROZEN.open("x") as stream:
            stream.write(json.dumps(rec, indent=2) + "\n")
        return
    frozen = json.loads(FROZEN.read_text())
    if args.remote:
        frozen.pop("local_only")
    if rec != frozen:
        raise SystemExit("Direct comparison freeze drift")
    if (args.preflight or args.author_run) and os.path.lexists(RUN):
        raise SystemExit("BAIL: output directory exists")
    print(">> Direct frozen hashes and limits passed", flush=True)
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
            or os.environ.get("RESULTS_SUBPATH") != "outputs/c2_direct/run"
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
            ["bash", str(GPC / "runpod/c2_pair_session.sh")],
            env={**os.environ, "C2_PAIR_PARENT": str(os.getpid())},
        )
        raise SystemExit(pair.guard(child, RUN / "logs/pod_rate.jsonl", start))


if __name__ == "__main__":
    main()
