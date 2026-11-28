#!/usr/bin/env python3
"""What C2's pods share (GPC_PLAN.md §19.22; the lead's 2026-11-28 8:25 AM item 3): the frozen-files check, the
deadline stop, and the throughput step.

**The deadline** (`CST_DEADLINE_EPOCH`, which the runner sets 0.25 h before its price): a loop stage starts no new
loop after it. A loop already running finishes; nothing is cut mid-loop, so every saved loop is whole. The third
pilot's and the diagnostic pod's stages had no such stop, and the watchdog's 4.5 h was their only limit (§19.21).

**The throughput step** (after the smoke): the same throughput loops at 16, 32 and 64 at once, each for a fixed
window. Completion tokens a second are counted at the client from every reply's usage over the window after a warm-up.
Errors (a loop's exception or a server error) and timeouts (a command the sandbox killed at 30 s, or a request
timeout) are counted too. Then each loop stops at its next step. The loops then run at the fastest setting with no
errors and no timeouts. The step's loops are written to their own file and never read as arm data.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GPC = HERE.parent
SETTINGS = (16, 32, 64)
WINDOW_S, WARMUP_S = 360, 60


def frozen_ok(name: str, gpc: Path | None = None) -> dict:
    rec = json.loads(((gpc or GPC) / "data" / name).read_text())
    got = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in rec["sha256"]}
    bad = sorted(f for f, h in rec["sha256"].items() if got[f] != h)
    return {"ok": not bad, "differ": bad, "commit": rec["commit"], "record": name}


def deadline() -> float | None:
    v = os.environ.get("CST_DEADLINE_EPOCH")
    return float(v) if v else None


def deadline_passed(now: float | None = None) -> bool:
    d = deadline()
    return d is not None and (now if now is not None else time.time()) >= d


class Counting:
    """Wraps a client: counts completion tokens with their time, errors and request timeouts, for the step."""

    def __init__(self, client, meter: dict, lock: threading.Lock):
        self.client, self.meter, self.lock = client, meter, lock

    def __call__(self, messages, tools, seed):
        try:
            r = self.client(messages, tools, seed)
        except Exception as e:  # noqa: BLE001  (counted, then raised so the loop records its error)
            with self.lock:
                self.meter["timeouts" if "timed out" in repr(e).lower() else "errors"] += 1
            raise
        with self.lock:
            self.meter["tokens"].append((time.time(), (r.get("usage") or {}).get("completion_tokens") or 0))
        return r


def tokens_per_s(meter: dict, t0: float, warmup: float = WARMUP_S, window: float = WINDOW_S) -> float:
    lo, hi = t0 + warmup, t0 + window
    return sum(n for t, n in meter["tokens"] if lo <= t <= hi) / max(1e-9, hi - lo)


def choose(results: list[dict]) -> int:
    """The fastest setting with no errors and no timeouts; 16 if none qualifies."""
    ok = [r for r in results if not r["errors"] and not r["timeouts"] and not r["command_timeouts"]]
    return max(ok, key=lambda r: r["tokens_per_s"])["concurrency"] if ok else SETTINGS[0]
