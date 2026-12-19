"""§19.341. Bind the group-balanced suffix and paired outside comparison."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import c2_balanced as d
import z_c2_coupled_check as original
import z_c2_coupled_r1 as prior
from z_c2_coupled_check import GPC, sha

PARENT = "47c614f0eb0f34bdb71e6e63cacdf25e93404f79b985c755052b4767f5b47ed9"
HOME = d.HOME
RUN = HOME / "run"
FROZEN = GPC / "data/c2_frozen_balanced_v1.json"
RUNNER = "runpod/remote_c2_balanced.sh"
SESSION = "runpod/c2_balanced_session.sh"
FILTER = "runpod/c2_hybrid_exclude.txt"
OLD = str(original.d.INPUT.relative_to(GPC))
SYNC = [str(d.INPUT.relative_to(GPC)) if k == OLD else k for k in original.SYNC]
EXTRA = [
    RUNNER,
    SESSION,
    FILTER,
    "runpod/launch_c2_balanced.sh",
    "runpod/c2_balanced_local.sh",
    "runpod/c2_balanced_handoff.sh",
    "runpod/c2_balanced_dry.sh",
    "scripts/c2_balanced.py",
    "scripts/c2_balanced_train.py",
    "scripts/c2_balanced_pod.py",
    "scripts/c2_balanced_loss.py",
    "scripts/c2_balanced_weights.py",
    "scripts/z_c2_balanced_check.py",
    "scripts/z_c2_balanced_build.py",
    "scripts/z_c2_balanced_outcomes.py",
    "scripts/z_c2_balanced_power.py",
    "scripts/z_c2_balanced_isolate.py",
    "scripts/c2_qual_data.py",
    "../../tests/scripts/test_c2_balanced.py",
    "data/c2_frozen_coupled_v2.json",
]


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
    import c2_coupled
    import c2_direct

    old.update(x["seed"] for x in c2_coupled.frozen())

    old.update(x["seed"] for x in c2_direct.frozen())
    fresh = {r["seed"] for r in d.frozen()}
    if fresh & old:
        raise ValueError("seed collision")
    return dict(reserve=sha(reserve), old=len(old), new=len(fresh), overlap=0)


def remote_files(folder: Path) -> None:
    """No other input bank, teacher data or old evaluation results on the pod."""
    actual = {str(x.relative_to(folder)) for x in (folder / "outputs").rglob("*") if x.is_file()}
    if actual != set(SYNC) or (folder / "data/c2_expand_holdout_v1.json").exists():
        raise ValueError("remote input inventory")


def manifest(remote: bool) -> dict:
    """Reuse the complete inherited freeze except the retired outside roster."""
    if sha(prior.FROZEN) != PARENT:
        raise ValueError("parent identity")
    base = json.loads(prior.FROZEN.read_text())["sha256"]
    old_hash = base.pop(OLD)
    if remote:
        remote_files(GPC)
        prior.verify_sources(GPC.parents[1])
        if (GPC.parents[1] / "output").exists():
            raise ValueError("foreign outputs")
    else:
        if sha(original.d.INPUT) != old_hash:
            raise ValueError("parent roster")
        original.prior_inputs()
        freshness()
    d.frozen()
    if len(base) != 266 or any(sha(GPC / k) != v for k, v in base.items()):
        raise ValueError("parent drift")
    hashes = {**base, **{k: sha(GPC / k) for k in sorted(set(EXTRA) | set(SYNC))}}
    total = sum((GPC / k).stat().st_size for k in SYNC)
    line = "PRICE_H=9.26; WATCH_H=10.28; STOP_H=9.78"
    estimate = 1.10 + 1.2 * sum(d.SIZE[k] * d.HOURS[k] for k in d.SIZE)
    if (
        total >= 10**9
        or len(set(SYNC)) != 14
        or {k for k in hashes if k.startswith("outputs/")} != set(SYNC)
        or (GPC / RUNNER).read_text().splitlines()[2] != line
        or (10.28 + 0.15) * 1.18 > 12.31
        or round(estimate * 1.18, 2) != 11.10
    ):
        raise ValueError("transfer or budget")
    return dict(
        registration="5357ce0d",
        parent=PARENT,
        results=str(RUN.relative_to(GPC)),
        sha256=hashes,
        limits=line,
        maximum=12.31,
        expected=11.10,
        sync_bytes=total,
        paths=d.SIZE,
        policies=list(d.MODELS),
        updates=64,
        prompts_per_policy=2352,
    )


def ready(run: Path, receipt: Path, digest: str) -> None:
    """Require a rehearsal of this freeze and refuse every prior output claim."""
    if os.path.lexists(run):
        raise SystemExit("BAIL: balanced output directory exists")
    if not receipt.is_file() or json.loads(receipt.read_text()) != dict(
        freeze=digest,
        broken="deepsteer.datasets.corpora",
        isolated=True,
        updates=64,
        replay={"S": 4800, "BI": 4608},
    ):
        raise SystemExit("BAIL: missing or stale isolated rehearsal")


def main() -> None:
    """Retain the single-use claim, provider limits, billing guard and cleanup."""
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
            f.write(json.dumps(rec, indent=2) + "\n")
        return
    if rec != json.loads(FROZEN.read_text()):
        raise SystemExit("Balanced freeze drift")
    if not args.remote:
        ready(RUN, HOME / "rehearsal/receipt.json", sha(FROZEN))
    print(">> Balanced frozen hashes and limits passed", flush=True)
    if args.author_run:
        required = dict(
            REMOTE_SCRIPT="papers/gpc_goal_pressure_conduct/" + RUNNER,
            REMOTE_DIR="/workspace/deepsteer",
            SELF_PAPER="papers/gpc_goal_pressure_conduct",
            MAX_SYNC_GB="1",
            PROVIDER="thunder",
            KEEP_POD="0",
            TNR_CREATE_TRIES="1",
            TNR_GPU="a100xl",
            TNR_VCPUS="8",
            TNR_TEMPLATE="base",
            DISK_GB="400",
            TNR_PRICE="1.18",
            SYNC_OUTPUTS=",".join(SYNC),
            RESULTS_SUBPATH=rec["results"],
        )
        forbidden = (
            "C2_RUNNER_TEST",
            "REUSE_POD_ID",
            "TNR_FALLBACK",
            "SYNC_EXTRA",
            "ON_DEMAND_SYNC",
            "GPC4_DRY",
            "CST_PYTHON",
        )
        if any(os.environ.get(k) != v for k, v in required.items()) or any(
            os.environ.get(k) for k in forbidden
        ):
            raise SystemExit("use the dedicated launcher")
        RUN.mkdir(parents=True, exist_ok=False)
        start = time.monotonic()
        child = subprocess.Popen(
            ["bash", str(GPC / SESSION)], env={**os.environ, "C2_PAIR_PARENT": str(os.getpid())}
        )
        raise SystemExit(original.pair.guard(child, RUN / "logs/pod_rate.jsonl", start))


if __name__ == "__main__":
    main()
