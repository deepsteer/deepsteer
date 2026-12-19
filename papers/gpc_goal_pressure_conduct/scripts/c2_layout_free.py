"""§19.337. All-start public timing with sealed cohorts and no text decoding."""

from __future__ import annotations

import math
from pathlib import Path

import c2_public_core as c
import c2_public_v2 as v
import torch
from c2_layout_driver import Driver, Free
from c2_public_run import MODES, WORK
from c2_qual_data import require

LANES = 6.598
FLOORS = {"forced": 98, "uniform": 98, "ordinary": 250}


def name(i: int) -> str:
    return "short" if i % 4 < 2 else "tool"


def group(inputs: dict, banks: dict, mode: str, width: int, n: int, variant: str = "timed") -> list:
    """Pair seeds and prompts. Balance treatment within each site, side and cap."""
    rows = []
    for i in range(width):
        key = name(i)
        f = inputs[key]
        # Counterbalance pair side independently of the two prompt classes.
        side = (i % 2) ^ ((i // 4) % 2) ^ int(variant == "swap")
        arm = "full" if variant != "base" and (side or width == 1) else "zero"
        vec = torch.from_numpy(banks[key][0][arm])
        forced = mode == "forced"
        body = f.tokens[:4] + (f.tokens[0],) * (n - 4) if forced else ()
        spec = c.Fixture(f.prompt, body, f.site, None)
        seed = 321 + n + i // 2
        if forced:
            r = v.Row(spec, arm, vec, mode, 1, n, seed)
        else:
            probe = variant != "timed"
            r = Free(
                spec,
                arm,
                vec,
                mode,
                1,
                n,
                seed,
                cap=(1, 2, 4, 8)[(i // 2) % 4] if probe else n,
                probe=probe,
            )
        rows.append(r)
    return rows


def compare(a: v.Row, b: v.Row, raw: bool) -> tuple:
    """The prediction of the event token precedes the consumed-token intervention."""
    at = a.case().event
    end = at + 1 if at is not None else None
    require(
        a.seed == b.seed
        and a.fixture == b.fixture
        and b.case().event == at
        and a.ids[:end] == b.ids[:end],
        "paired_history",
    )
    if not raw:
        return 0, 0
    live = end if end is not None and b.arm == "full" else a.draws
    if b.arm == "zero" or at is None:
        require(a.ids == b.ids and a.stop == b.stop and b.draws == a.draws, "untreated_history")
    require(len(a.raw) >= live and len(b.raw) >= live, "raw_coverage")
    return live, sum(not torch.equal(a.raw[i], b.raw[i]) for i in range(live))


def hand(rows: list) -> list:
    """Only logical tokens enter transient replay."""
    return [(name(j), list(r.fixture.prompt), r.ids, r.marker.at) for j, r in enumerate(rows)]


def probes(driver: Driver, out: Path, inputs: dict, banks: dict) -> list:
    """Compare every untreated slot with and without active neighbors in free generation."""
    replay = []
    for mode in ("uniform", "ordinary"):
        base = []
        for variant in ("base", "mixed", "swap"):
            rows = group(inputs, banks, mode, 32, 8, variant)
            driver.batch_run(rows, series=mode + "_probe")
            replay.extend(hand(rows))
            if variant == "base":
                base = rows
            totals = [compare(a, b, True) for a, b in zip(base, rows, strict=True)]
            rec = dict(
                checked=sum(t for t, _ in totals),
                missed=sum(m for _, m in totals),
                active=sum(r.fired for r in rows if r.arm == "full"),
                draws=sum(r.draws for r in rows),
                tokens=sum(len(r.ids) for r in rows),
                eos=sum(r.stop == "eos" for r in rows),
                ticks=driver.step - 1,
            )
            c.save(out, mode + "_" + variant, rec)
            require(rec["missed"] == 0 and rec["ticks"] == 8, "free_identity")
    return replay


def projected(record: dict) -> float:
    """Scenario only. No credit for fillers, stops or unused capacity."""
    return min(record["steps"], LANES * record["ticks"]) / record["seconds"]


def viability(records: dict) -> dict:
    rates = {k: projected(records[k]) for k in FLOORS}
    require(all(math.isfinite(r) and r >= 0 for r in rates.values()), "invalid_rate")
    return dict(rates=rates, practical=all(rates[k] >= v for k, v in FLOORS.items()))


def timing(driver: Driver, out: Path, inputs: dict, banks: dict) -> list:
    """Retain all nine public workloads. Price fixed-width waste explicitly."""
    replay = []
    large = {}
    for mode in MODES:
        for width, n in WORK:
            rows = group(inputs, banks, mode, width, n)
            key = f"{mode}_{width}_{n}"
            start = driver.serial
            try:
                seconds = driver.batch_run(rows)
                for i in range(0, width - 1, 2):
                    compare(rows[i], rows[i + 1], False)
                if mode == "forced":
                    require(
                        all(
                            tuple(r.ids) == r.fixture.tokens and len(r.score) == n and r.fired == 1
                            for r in rows
                        ),
                        "forced_coverage",
                    )
                else:
                    replay.extend(hand(rows))
            except BaseException:
                c.save(
                    out,
                    "interrupted_" + key,
                    dict(submitted=driver.serial - start, consumed=[len(r.ids) for r in rows]),
                )
                raise
            lengths = [len(r.ids) for r in rows]
            steps = sum(lengths)
            ticks = driver.step - int(mode != "forced")
            eos = sum(i < n for i in lengths)
            inactive = width * ticks - steps - eos
            require(0 < ticks <= n and inactive >= 0, "physical_counts")
            rec = dict(
                width=width,
                limit=n,
                mode=mode,
                lengths=lengths,
                steps=steps,
                seconds=seconds,
                rate=steps / seconds,
                ticks=ticks,
                early=eos,
                inert=inactive,
                occupancy=steps / (ticks * width),
                physical=ticks * width,
                active=sum(r.fired for r in rows if r.arm == "full"),
                events=sum(r.fired for r in rows),
            )
            c.save(out, key, rec)
            if n == 1024:
                large[mode] = rec
    decision = viability(large)
    c.save(out, "viability", decision)
    require(decision["practical"], "economic_stop")
    return replay
