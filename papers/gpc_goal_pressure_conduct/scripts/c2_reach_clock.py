"""§19.304. Account for native rectangular batches and possible tool continuations."""

from __future__ import annotations

import math
from collections import Counter

STORY = 424.196461449
TOOL = 160 * 8.39419889 / 77
SHARED = ["story8", "tool8", "story24", "tool24", "tool32", "story20"] * 2
SWAPS = ["story8", "story24", "tool8", "tool24"] * 2
FREE = ["story8", "story24"] * 5 + ["tool8", "tool24", "tool32"]
FOLLOW = "tool1"
PLAN = Counter(SHARED + (SWAPS + FREE) * 2 + [FOLLOW] * 48)


def allowance(key: str) -> float:
    """Use the measured eight-wide base and conservative larger-width multiplier."""
    if key not in PLAN:
        raise ValueError("unregistered block")
    return (STORY if key.startswith("story") else TOOL) * (
        1.25 if key.endswith(("20", "24", "32")) else 1
    )


def price() -> dict:
    """Include all 48 follow-ups and external time."""
    h = 2.30 + sum(allowance(k) * n for k, n in PLAN.items()) / 3600
    return dict(
        runner_h=round(h, 6),
        allowance=0.15,
        expected=math.ceil((h + 0.15) * 118) / 100,
        maximum=math.ceil((11 + 0.15) * 118) / 100,
    )


class Forecast:
    """Release only the unreachable suffix of a fully decided stage."""

    def __init__(self) -> None:
        self.left = PLAN.copy()
        self.high = {k: allowance(k) for k in PLAN}
        self.used = Counter()
        self.total = 0.0

    def take(self, key: str, duration: float) -> None:
        """Meter elapsed block wall time once, including stopped rows."""
        if self.left[key] < 1 or not math.isfinite(duration) or duration <= 0:
            raise ValueError("block meter")
        self.used[key] += 1
        self.left[key] -= 1
        self.total += duration
        self.high[key] = max(self.high[key], duration)

    def end(self, phase: str) -> None:
        """Reconcile baseline or independent site stage before dropping any reservations."""
        if phase == "baseline":
            actual = capacity = Counter(SHARED)
        else:
            capacity = Counter(SWAPS + FREE)
            if phase in {"coverage", "derivative", "dose"}:
                actual = Counter()
            elif phase == "transport":
                actual = Counter(SWAPS)
            elif phase in {"pass", "rehearsed", "execution", "leverage"}:
                actual = capacity
            else:
                raise ValueError("unknown release")
        count = self.used.pop(FOLLOW, 0)
        if self.used != actual or count > 16 or (actual != capacity and count):
            raise ValueError("stage blocks")
        self.left.subtract(capacity - actual)
        self.left[FOLLOW] -= 16 - count
        if min(self.left.values()) < 0:
            raise ValueError("stage budget")
        self.used.clear()

    def record(self, calls: int, elapsed: float, available: float, peak: float) -> dict:
        """Reserve unspent fixed work, 15 percent headroom and closure time."""
        reserve = max(0.0, 6480 - (elapsed - self.total))
        future = sum(self.high[k] * n for k, n in self.left.items())
        return dict(
            calls=calls,
            elapsed=elapsed,
            generation=self.total,
            remaining=dict(self.left),
            high=dict(self.high),
            projected=1.15 * future + reserve + 45,
            available=available,
            peak=peak,
        )


def validate(row: dict) -> None:
    """The time gate binds from the first balanced draw. Memory always binds."""
    if not (
        0 <= row["peak"] < 0.92
        and row["available"] > 0
        and (row["calls"] < 16 or row["projected"] < row["available"])
    ):
        raise ValueError("projection")


def reconcile(records: list, journal: list, stages: dict) -> None:
    """Reprice every reached batch from the journal. Require exact stage releases."""
    from c2_qual_data import require

    clock = Forecast()
    boundaries = iter([("baseline", "baseline"), *stages.items()])
    count = 0
    releases = 0
    elapsed = 0.0
    for row in records:
        key = row["key"]
        require(row["elapsed"] >= elapsed, "monotone elapsed")
        elapsed = row["elapsed"]
        if key:
            width = int(key.removeprefix("story").removeprefix("tool"))
            block = journal[count : count + width]
            require(
                len(block) == width
                and row["release"] is None
                and all(
                    x["id"].startswith("tool/") == key.startswith("tool")
                    and x["arm"] == row["phase"]
                    and (x["turn"] > 0) == (width == 1)
                    for x in block
                ),
                "block identity",
            )
            clock.take(key, row["duration"])
            count += width
        elif row["release"]:
            require((row["phase"], row["release"]) == next(boundaries, None), "clock boundary")
            clock.end(row["release"])
            releases += 1
        else:
            require(row["phase"] in ("derivative", "mechanism", "swaps"), "clock phase")
        expect = clock.record(count, elapsed, row["available"], row["peak"])
        require(
            all(row[k] == v for k, v in expect.items()) and elapsed >= clock.total,
            "forecast receipt",
        )
        validate(row)
    require(
        count == len(journal) and releases == 3 and not any(clock.left.values()), "incomplete clock"
    )
