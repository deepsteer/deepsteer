"""§19.324. Bounded single-device reclamation after a joined process."""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

from c2_qual_data import require

WINDOW = 30
QUERY = 3
MIB = 1 << 20


def _read(field: str, deadline: float) -> list[int]:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("release deadline")
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-" + field, "--format=csv,noheader,nounits"],
        timeout=min(QUERY, remaining),
        text=True,
        stderr=subprocess.DEVNULL,
    )
    if time.monotonic() >= deadline:
        raise TimeoutError("late telemetry")
    values = []
    for cell in raw.splitlines():
        cell = cell.strip()
        require(cell.isascii() and cell.isdecimal() and len(cell) <= 10, "invalid telemetry")
        values.append(int(cell))
    return values


def free(deadline: float) -> int:
    """Require one integer MiB observation, never infer a value from an error."""
    (value,) = _read("gpu=memory.free", deadline)
    return value


def _persist(stream: Any, data: dict) -> None:
    stream.write(json.dumps(data, allow_nan=False, sort_keys=True) + "\n")
    stream.flush()


def release(
    out: Path, stage: str, joined: float, exit_code: int | None, before: int, stats: dict | None
) -> dict:
    """Keep worker exit independent of occupancy and the first sample independent of the last."""
    deadline = joined + WINDOW
    with (out / (stage + "_exit.json")).open("x") as receipt:
        json.dump(
            dict(stage=stage, exit_code=exit_code, before=before, stats=stats),
            receipt,
            allow_nan=False,
        )
    with (out / (stage + "_release.jsonl")).open("x") as stream:
        reason = "worker_exit"
        try:
            require(type(exit_code) is int and exit_code == 0, "worker exit")
            reason = "payload"
            require(stats is not None, "missing payload")
            reason = "allocation"
            require(
                0 < stats["peak"] < 0.92 * stats["device"]
                and stats["oom"] == 0
                and 0 < before <= stats["device"] // MIB,
                "allocation",
            )
            streak = 0
            for index in range(WINDOW):
                if index:
                    reason = "timeout"
                    if time.monotonic() + 1 >= deadline:
                        break
                    time.sleep(1)
                reason = "memory"
                val = free(deadline)
                require(val <= stats["device"] // MIB, "memory range")
                elapsed = time.monotonic() - joined
                _persist(stream, dict(index=index, free_mib=val, elapsed=elapsed))
                reason = "holders"
                pids = _read("compute-apps=pid", deadline)
                require(all(p > 0 for p in pids), "invalid PID")
                end = time.monotonic() - joined
                if end >= WINDOW:
                    raise TimeoutError("late holder count")
                streak = streak + 1 if not pids and val * 100 >= 95 * before else 0
                _persist(stream, dict(index=index, holders=len(pids), elapsed=end, streak=streak))
                if streak == 2:
                    _persist(stream, dict(stop="stable", elapsed=end))
                    return dict(after=val, release_seconds=end, samples=index + 1)
            reason = "timeout"
            raise TimeoutError("reclamation")
        except Exception as exc:
            if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
                reason = "timeout"
            _persist(
                stream,
                dict(stop=reason, elapsed=time.monotonic() - joined, error=type(exc).__name__),
            )
            raise


def verify(out: Path, stage: str) -> None:
    """Reconstruct a first stable pair from the raw ordered observations."""
    saved = json.loads((out / (stage + ".json")).read_text())
    receipt = json.loads((out / (stage + "_exit.json")).read_text())
    stats = receipt["stats"]
    require(
        type(receipt["exit_code"]) is int
        and receipt["exit_code"] == 0
        and receipt["stage"] == saved["stage"] == stage
        and saved["before"] == receipt["before"]
        and stats == {k: saved[k] for k in ("peak", "reserved", "device", "oom")}
        and 0 < stats["peak"] < stats["device"] * 0.92
        and stats["oom"] == 0
        and 0 < saved["before"] <= stats["device"] // MIB,
        "worker receipt",
    )
    entries = [
        json.loads(line) for line in (out / (stage + "_release.jsonl")).read_text().splitlines()
    ]
    last = entries.pop()
    n = saved["samples"]
    require(type(n) is int and 2 <= n <= WINDOW and len(entries) == 2 * n, "sample count")
    ready = False
    previous = -1.0
    for j in range(n):
        a, b = entries[2 * j : 2 * j + 2]
        value = a["free_mib"]
        count = b["holders"]
        require(
            a["index"] == b["index"] == j
            and type(value) is int
            and type(count) is int
            and 0 <= value <= stats["device"] // MIB
            and count >= 0
            and math.isfinite(a["elapsed"])
            and previous + 1 <= a["elapsed"] <= b["elapsed"] < 30,
            "observation",
        )
        previous = b["elapsed"]
        ok = count == 0 and value >= (saved["before"] * 19 + 19) // 20
        require(
            (ready and ok) == (j == n - 1) and b["streak"] == (1 + int(ready) if ok else 0),
            "first stable pair",
        )
        ready = ok
    require(
        saved["after"] == entries[-2]["free_mib"]
        and saved["release_seconds"] == previous
        and last == dict(stop="stable", elapsed=previous)
        and saved["seconds"] >= previous,
        "release",
    )
