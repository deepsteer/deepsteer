"""Offline post-deletion check for the corrected public proof only."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from c2_gdn_dispatch import DIGEST
from c2_gdn_phases import plan
from c2_public_audit import STAGES, load
from c2_qual_data import require
from c2_release_memory import verify
from c2_residual_audit import reconcile as prior
from z_c2_gdn_check import FROZEN, RUN, manifest


def reconcile(out: Path, width: int = 2560) -> dict:
    """Reconcile all scheduled coordinate deliveries against actual pulse counts."""
    summary = prior(out, width)
    for stage in STAGES:
        phases = [json.loads(x) for x in (out / (stage + "_phases.jsonl")).read_text().splitlines()]
        require(
            phases == [{"phase": p} for p in plan(stage)]
            and not (out / (stage + "_failure.json")).exists(),
            "phase completion",
        )
    choice = load(out, "backend")
    require(
        choice
        in [
            dict(prefill="triton", decode=key, wrappers=152, targets=12)
            for key in ("cuda", "triton")
        ],
        "backend",
    )
    stats = load(out, "dispatch")
    require(
        set(stats) == {"served", "lookups", "launches", "attached", "split_k", "block_k", "tuning"}
        and all(type(v) is int and v > 0 for k, v in stats.items() if k != "tuning")
        and stats["lookups"] == stats["launches"] >= stats["served"] == stats["attached"] * 152
        and (stats["split_k"], stats["block_k"], stats["tuning"]) == (1, 256, DIGEST),
        "dispatch",
    )
    for name in ("short", "tool", "long", "terminal"):
        sham = load(out, "a101_" + name)
        panel = load(out, "panel_" + name)
        for arm in ("zero", "sham", "repeat"):
            require(load(out, f"early_{name}_{arm}") == sham[arm], "sham record")
        require(
            load(out, f"early_{name}_mixed")
            == {k: panel[k] for k in ("changes", "cross", "bystander")},
            "mixed record",
        )
        if name != "long":
            require(load(out, f"early_{name}_solo") == panel["solo"], "solo record")
    for key, val in load(out, "inactive").items():
        require(load(out, "early_" + key) == val, "inactive record")
    return dict(summary, dispatch=stats)


def main() -> None:
    """Local, post-deletion verification only, with no calls to a provider."""
    require(manifest(False) == json.loads(FROZEN.read_text()), "frozen inputs")

    require(sys.version_info[:2] == (3, 11), "Python 3.11")
    status = load(RUN / "logs", "collection_status")
    require(status == dict(complete=True, exit=0), "partial")
    files = sorted(p for p in RUN.iterdir() if p.is_file() and p.name != "bank.sha256")
    require(
        all(
            (
                p.suffix == ".json"
                or p.name
                in {s + ext for s in STAGES for ext in ("_release.jsonl", "_phases.jsonl")}
            )
            and not p.is_symlink()
            for p in files
        )
        and {p.name for p in RUN.iterdir() if p.is_dir()} == {"logs"},
        "foreign files",
    )
    lines = [hashlib.sha256(p.read_bytes()).hexdigest() + "  ./" + p.name for p in files]
    require((RUN / "bank.sha256").read_text().splitlines() == lines, "manifest")
    for stage in STAGES:
        verify(RUN, stage)
    result = reconcile(RUN)
    require(result == load(RUN, "summary"), "accounting")
    print(result)


if __name__ == "__main__":
    main()
