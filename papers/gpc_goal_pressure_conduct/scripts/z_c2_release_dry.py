"""Isolated CPU rehearsal of the §19.324 supervisor with real process boundaries."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from typing import Any
from unittest.mock import patch

import c2_release_memory as memory
import c2_release_pod as pod
from c2_qual_data import require


def fixture(pipe: Any, stage: str, path: Path, payload: Any) -> None:
    """Pass host arrays forward and integer IDs back. No GPU library in the child."""
    import numpy as np

    if stage == "reference":
        require(payload is None, "initial")
        result = {"x": np.arange(2560, dtype=np.float32)}
    elif stage == "serve":
        require(np.array_equal(payload["x"], np.arange(2560)), "host array")
        result = [(1, 2, 3)]
    else:
        require(stage == "replay" and payload == [(1, 2, 3)], "transient handoff")
        result = {"rows": 1}
    pipe.send((result, dict(peak=9937079296, reserved=10280239104, device=85119205376, oom=0)))
    pipe.close()


def exercise(out: Path) -> None:
    """Start real CPU children and simulate the failing first observation at each join."""
    from z_c2_release_dry import fixture as spawned

    out.mkdir()
    samples = iter(["81176", "70924", "", "77117", "", "77118", "", "81176", ""] * 3)

    def query(cmd: list, **options: Any) -> str:
        require(cmd[0] == "nvidia-smi" and 0 < options["timeout"] <= 3, "bounded telemetry")
        return next(samples)

    with (
        patch.object(pod, "RUN", out),
        patch.object(pod, "child", spawned),
        patch.object(memory.subprocess, "check_output", query),
        patch.object(pod, "reconcile", return_value={"synthetic": True}),
    ):
        pod.supervise(mp.get_context("spawn"), Path("."))
    for stage in pod.STAGES:
        memory.verify(out, stage)
        rec = json.loads((out / (stage + ".json")).read_text())
        require(rec["samples"] == 4 and rec["after"] == 81176, "recovery")
    require(next(samples, None) is None, "full schedule")
    print("Verified three joined CPU workers, first miss, threshold and stable release.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", type=Path, required=True)
    exercise(parser.parse_args().dry_run)
