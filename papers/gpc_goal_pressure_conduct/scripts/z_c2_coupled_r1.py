"""§19.280. A83 replacement launcher. No changes to the registered learner or evaluation."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import z_c2_coupled_check as original
from z_c2_coupled_check import GPC, SYNC, sha

PARENT = "76a7077f63416fa309529a585098ca5dd3d5cf0a5ba7057f8849a663a74f0b98"
PARTIAL = "65073967b7bd4bdd25d01b82b3ba52e0827b31dd645eaddea552c3cafa5452a9"
EVIDENCE = "4502643ae28b1309a722dc61d30a50a494010f6ef20a2d52012e94ec14f2b6ee"
HOME = original.RUN.parent
RUN = HOME / "run_r1"
FROZEN = GPC / "data/c2_frozen_coupled_v2.json"
RUNNER = "runpod/remote_c2_coupled_r1.sh"
SESSION = "runpod/c2_coupled_r1_session.sh"
FILTER = "runpod/c2_coupled_r1_exclude.txt"
CORPORA = "deepsteer/datasets/corpora"
SOURCES = ("__init__.py", "declarative.py", "general.py", "gutenberg.py")
EXTRA = [
    RUNNER,
    SESSION,
    FILTER,
    "runpod/launch_c2_coupled_r1.sh",
    "runpod/c2_coupled_r1_local.sh",
    "runpod/c2_coupled_r1_handoff.sh",
    "scripts/z_c2_coupled_r1.py",
    "scripts/z_c2_coupled_isolate.py",
    "../../tests/scripts/test_c2_coupled_r1.py",
    "../../tests/scripts/st_tiny.py",
    "data/c2_frozen_coupled_v1.json",
    *["../../" + CORPORA + "/" + name for name in SOURCES],
]


def archive(home: Path = HOME) -> None:
    """Bind all original partials and audit files at their original paths."""
    paths = set()
    for name, digest in (("partial", PARTIAL), ("evidence", EVIDENCE)):
        path = home / f"ramv3vec_audit/{name}.sha256"
        if sha(path) != digest:
            raise ValueError("original manifest")
        for line in path.read_text().splitlines():
            value, key = line.split("  ", 1)
            p = home / key
            if p.is_symlink() or sha(p) != value:
                raise ValueError("original artifact")
            if name == "partial":
                paths.add(p)
    tree = home / "run"
    if (
        tree.is_symlink()
        or len(paths) != 13
        or paths != {p for p in tree.rglob("*") if p.is_file()}
    ):
        raise ValueError("original inventory")


def verify_sources(root: Path) -> None:
    """The staged package must contain exactly its four regular Python files."""
    pkg = root / CORPORA
    if (
        pkg.is_symlink()
        or {p.name for p in pkg.iterdir()} != set(SOURCES)
        or any(p.is_symlink() or not p.is_file() for p in pkg.iterdir())
    ):
        raise ValueError("corpus package inventory")


def scope(gpc: Path = GPC) -> None:
    """Allow only the specified transfer, output and guard substitutions."""
    runner = (
        (gpc / original.RUNNER)
        .read_text()
        .replace('outputs/c2_coupled/run"', 'outputs/c2_coupled/run_r1"')
        .replace('z_c2_coupled_check.py" --remote', 'z_c2_coupled_r1.py" --remote')
    )
    session = (
        (gpc / "runpod/c2_coupled_session.sh")
        .read_text()
        .replace("c2_coupled_exclude.txt", "c2_coupled_r1_exclude.txt")
    )
    prefix = f"/{CORPORA}/"
    rules = "".join(f"+ {prefix}{name}\n" for name in SOURCES) + prefix + "*\n"
    exclude = (gpc / "runpod/c2_coupled_exclude.txt").read_text().replace(prefix + "\n", rules)
    for path, expected in ((RUNNER, runner), (SESSION, session), (FILTER, exclude)):
        if (gpc / path).read_text() != expected:
            raise ValueError("unapproved operational drift: " + path)


def manifest(remote: bool) -> dict:
    """Revalidate the entire v1 freeze before adding new dependencies."""
    if sha(original.FROZEN) != PARENT:
        raise ValueError("parent freeze")
    parent = json.loads(original.FROZEN.read_text())
    if remote:
        parent.pop("local_only")
        verify_sources(GPC.parents[1])
    else:
        archive()
    if original.manifest(remote) != parent:
        raise ValueError("original comparison drift")
    scope()
    return dict(
        amendment="48c9031e",
        registration=parent["registration"],
        parent=PARENT,
        failed_attempt=PARTIAL,
        results=str(RUN.relative_to(GPC)),
        sha256={**parent["sha256"], **{p: sha(GPC / p) for p in EXTRA}},
        limits=parent["limits"],
        maximum=parent["maximum"],
        expected=parent["expected"],
        sync_bytes=parent["sync_bytes"],
        paths=parent["paths"],
        policies=parent["policies"],
        updates=parent["updates"],
        prompts_per_policy=parent["prompts_per_policy"],
    )


def ready(run: Path, receipt: Path, digest: str) -> None:
    """Require a rehearsal of this freeze and refuse every prior output claim."""
    if os.path.lexists(run):
        raise SystemExit("BAIL: replacement output directory exists")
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
        raise SystemExit("Coupled replacement freeze drift")
    if not args.remote:
        ready(RUN, HOME / "rehearsal_r1/receipt.json", sha(FROZEN))
    print(">> Coupled replacement frozen hashes and limits passed", flush=True)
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
