"""Offline post-deletion check for the corrected public proof only."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from c2_public_audit import STAGES, load
from c2_public_audit import reconcile as prior
from c2_qual_data import require
from c2_release_memory import verify
from z_c2_residual_check import FROZEN, RUN, manifest


def reconcile(out: Path, width: int = 2560) -> dict:
    """Reconcile all scheduled coordinate deliveries against actual pulse counts."""
    summary = prior(out)
    r = load(out, "route")
    require(
        all(type(r[k]) is int and r[k] >= 0 for k in ("coordinates", "clipped", "preserved"))
        and r["coordinates"] == r["pulses"] * width == r["clipped"] + r["preserved"],
        "remainder counts",
    )
    return dict(summary, clipped=r["clipped"], preserved=r["preserved"])


def main() -> None:
    """Local, post-deletion verification only, with no calls to a provider."""
    require(manifest(False) == json.loads(FROZEN.read_text()), "frozen inputs")

    require(sys.version_info[:2] == (3, 11), "Python 3.11")
    status = load(RUN / "logs", "collection_status")
    require(status == dict(complete=True, exit=0), "partial")
    files = sorted(p for p in RUN.iterdir() if p.is_file() and p.name != "bank.sha256")
    require(
        all(
            (p.suffix == ".json" or p.name in {s + "_release.jsonl" for s in STAGES})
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
