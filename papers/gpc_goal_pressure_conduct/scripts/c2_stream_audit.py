"""§19.312. Append-only operational phases, independently replayed. No prompt metadata."""

from __future__ import annotations

import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import c2_reach_a96 as parent
import c2_stream_grad as grad
import torch
from c2_decode_rules import SITES
from c2_native_replay import load
from c2_qual_data import require

TRIPLE = ["forward", "backward", "graph_release"] * 3
FD = ["finite_difference"] * 2
STRESS = (
    ["joint_bf16", "load_second", "convert", "joint_fp32"]
    + TRIPLE
    + FD
    + ["agreement"]
    + (TRIPLE + FD) * 2
    + ["model_release"]
)
STAGES = set(
    STRESS
    + [
        "load_primary",
        "parity",
        "post_parity",
        "baseline",
        "probe_story",
        "probe_tool",
        "mechanism",
        "transport",
        "execution",
        "geometry",
        "bf16_release",
    ]
)
MEM = {
    "at",
    "allocated",
    "peak_allocated",
    "reserved",
    "peak_reserved",
    "inactive_split",
    "retries",
    "ooms",
    "device_free",
    "device_total",
}


def acceptable(sample: dict) -> None:
    """Apply the original live-memory ceiling without resetting peak counters."""
    require(
        sample.keys() == MEM
        and math.isfinite(sample["at"])
        and all(type(x) is int and x >= 0 for k, x in sample.items() if k != "at")
        and sample["allocated"] <= sample["peak_allocated"] < 0.92 * sample["device_total"]
        and sample["allocated"] <= sample["reserved"] <= sample["peak_reserved"]
        and sample["peak_allocated"] <= sample["peak_reserved"]
        and sample["device_free"] <= sample["device_total"]
        and sample["inactive_split"] <= sample["reserved"]
        and sample["ooms"] == 0,
        "allocator safety",
    )


class Audit:
    """Fixed vocabulary only. Keep the last begin marker even on abrupt process loss."""

    def __init__(self, out: Path, dry: bool):
        self.dest = out / "phases.jsonl"
        self.dest.touch(exist_ok=False)
        self.dry = dry
        self.index = 0

    def _write(self, name: str, status: str, sample: dict | None) -> None:
        with self.dest.open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        seq=self.index,
                        phase=name,
                        status=status,
                        time=time.monotonic(),
                        memory=sample,
                    ),
                    allow_nan=False,
                )
                + "\n"
            )
            f.flush()
            os.fsync(f.fileno())
        self.index += 1

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Synchronize on success. Never emit exception text or wait for a failed device."""
        require(name in STAGES, "phase vocabulary")
        self._write(name, "begin", None)
        try:
            yield
            sample = None
            if not self.dry:
                torch.cuda.synchronize()
                sample = parent.memory()
                acceptable(sample)
                require(time.time() < float(os.environ["CST_DEADLINE_EPOCH"]), "deadline")
            self._write(name, "end", sample)
        except BaseException as exc:
            sample = None
            if not self.dry:
                try:
                    sample = parent.memory()
                except Exception:
                    pass
            self._write(
                name, "oom" if isinstance(exc, torch.OutOfMemoryError) else "failed", sample
            )
            raise


def schedule(out: Path, dry: bool) -> list:
    """Derive all required stage receipts from sealed decisions and gradient receipts."""
    expected = ["load_primary"] + ([] if dry else ["parity"]) + STRESS
    expected += ([] if dry else ["post_parity"]) + ["baseline"]
    for site in SITES:
        folder = out / site
        expected.append("geometry")
        if not load(folder / "coverage.json")["initial"]:
            continue
        if not dry:
            records = [
                json.loads(v) for v in (folder / "derivatives.jsonl").read_text().splitlines()
            ]
            expected += ["joint_bf16"] * sum(not r["fp"] for r in records) + ["bf16_release"]
            fp = [r for r in records if r["fp"]]
            if fp:
                expected += ["load_second", "convert"]
                for r in fp:
                    expected += TRIPLE
                    if r["norm"] > 1e-10:
                        expected += FD
                expected.append("model_release")
        if not (folder / "mechanism.json").exists():
            continue
        if not dry:
            expected += ["probe_story", "probe_tool"]
        expected.append("mechanism")
        if (folder / "transport.json").exists():
            expected.append("transport")
        if (folder / "execution.json").exists():
            expected.append("execution")
    return expected


def verify(out: Path, dry: bool) -> None:
    """Reject missing, failed or reordered phases even when a summary exists."""
    stress = load(out / "stress.json")
    require(stress["lengths"] == ([48, 64, 96] if dry else [256, 2048, 4608]), "stress lengths")
    require(load(out / "agreement.json") == stress["paired"], "control receipt")
    grad.validate(stress["paired"])
    for k in ("early", "late", "bf16"):
        r = stress[k]
        require(
            r["norm"] > 1e-10
            and all(
                math.isfinite(r[i]) for i in ("norm", "base", "repeat" if k == "bf16" else "fd")
            ),
            "stress finite",
        )
    if not dry:
        p = load(out / "post_parity.json")
        require(
            p["tag"] == "waveb" and p["passes"] is True and p["parity_unresolved"] is False,
            "post parity",
        )
    phases = [json.loads(v) for v in (out / "phases.jsonl").read_text().splitlines()]
    expected = [(p, s) for p in schedule(out, dry) for s in ("begin", "end")]
    require(len(phases) == len(expected), "phase coverage")
    last = 0.0
    prev = None
    for i, (r, (name, status)) in enumerate(zip(phases, expected, strict=True)):
        require(
            r.keys() == {"seq", "phase", "status", "time", "memory"}
            and (r["seq"], r["phase"], r["status"]) == (i, name, status)
            and math.isfinite(r["time"])
            and r["time"] >= last,
            "phase identity",
        )
        last = r["time"]
        mem = r["memory"]
        if dry or status == "begin":
            require(mem is None, "unexpected counters")
        else:
            acceptable(mem)
            if prev:
                require(
                    mem["device_total"] == prev["device_total"]
                    and all(
                        mem[k] >= prev[k] for k in ("peak_allocated", "peak_reserved", "retries")
                    ),
                    "reset counters",
                )
            prev = mem
