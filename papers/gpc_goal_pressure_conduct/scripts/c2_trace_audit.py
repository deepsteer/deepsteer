"""Offline post-deletion check for the corrected public proof only."""

from __future__ import annotations

import hashlib
import json
import sys

from c2_prefix_audit import reconcile
from c2_public_audit import STAGES, load
from c2_qual_data import require
from c2_release_memory import verify
from z_c2_trace_check import FROZEN, RUN, manifest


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
