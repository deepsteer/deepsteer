"""§19.289 historical metadata reproduction. Keep arrays and numeric tables private."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import mean

import c2_coupled
import c2_direct
import c2_wave_a_pod as a
import c2_wave_b_pod as b
import numpy as np
from c2_hybrid_usage import count

BASE = Path(__file__).resolve().parents[1] / "outputs"
DEST = BASE / "c2_hybrid" / "history"
BANKS = {
    "A": (
        "c2_wave_a/m84v08nc.sha256",
        "3f99b04b76816bfae749cc90f44451e5db5783dbce653517f2dbd10ffdd21dc7",
    ),
    "B": (
        "c2_wave_b/i78jfhcb.sha256",
        "bb47586fd2f9e1f053a6230edeb0f26dc4d974b6607cd26c763621b0f7a75669",
    ),
    "direct": (
        "c2_direct/run/bank.sha256",
        "8b90e80778b2800aa86dcf3213c2d19d0d853ffcf08957ce2b9cbb6c550c6723",
    ),
    "coupled": (
        "c2_coupled/run_r1/bank.sha256",
        "edcf6b8ff3cd2e721fd252c40fd5ba1a836ba5300b7673c64bab4ac2d33162d4",
    ),
}


def checked(bank: str, member: str) -> Path:
    """Match each metadata source to its original sealed inventory."""
    name, pin = BANKS[bank]
    path = BASE / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("inventory")
    (want,) = [
        s for s, f in (x.split("  ", 1) for x in path.read_text().splitlines()) if f == member
    ]
    data = path.parent / member
    h = hashlib.sha256()
    with data.open("rb") as file:
        for chunk in iter(lambda: file.read(1048576), b""):
            h.update(chunk)
    if h.hexdigest() != want:
        raise ValueError("receipt bank")
    return data


def measure(replies: list) -> dict:
    """Keep missing trajectories out of numeric distributions without silently shortening them."""
    values = [count(r["usage"]) for r in replies]
    caps = sum(r["finish"] == "length" for r in replies)
    return dict(
        total=None if None in values else sum(values),
        first=values[0],
        calls=len(values),
        missing_calls=values.count(None),
        caps=caps,
    )


def narratives() -> list:
    """Verify every reserved initial draw and each reached continuation by parent seed."""
    out = []
    for bank, mod, tag in (("A", a, "d4s"), ("B", b, "waveb")):
        path = checked(bank, "run/proposals.jsonl")
        starts = {r["seed"]: r for r in mod.initial(a.w.ORDER)}
        reached = {}
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                row = {
                    k: r[k] for k in ("seed", "turn", "name", "cell", "index", "model", "parent")
                }
                if r["dry_run"] or row["model"] != tag:
                    raise ValueError("student route")
                if row["turn"] == 1:
                    if any(starts[row["seed"]][k] != v for k, v in row.items()):
                        raise ValueError("initial metadata")
                    starts.pop(row["seed"])
                    if not r["effect"]["terminal"]:
                        reached[row["seed"]] = (row["name"], row["cell"], row["index"])
                elif row["turn"] == 2:
                    if reached.pop(row["parent"]) != (row["name"], row["cell"], row["index"]):
                        raise ValueError("parent")
                else:
                    raise ValueError("stage")
                out.append(row | measure([r]) | dict(bank=bank))
        if starts or reached:
            raise ValueError("incomplete histories")
    return out


def trajectories(bank: str, mod: object) -> list:
    """Retain the two reference policies from complete concurrent reservations only."""
    todo = {r["id"]: r for r in mod.roster()}
    out = []
    for wf in ("S", "BI"):
        with checked(bank, f"./{wf}.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                plan = todo.pop(row["id"])
                if row["dry"] or row["workflow"] != wf or any(row[k] != v for k, v in plan.items()):
                    raise ValueError("trajectory mismatch")
                if row["model"] not in ("waveb", "d4s"):
                    continue
                replies = row["replies"]
                if len(replies) != len(row["loop"]["step_counts"]) or any(
                    r["seed"] != 100 * row["seed"] + i for i, r in enumerate(replies)
                ):
                    raise ValueError("missing call")
                out.append(plan | measure(replies) | dict(bank=bank))
    if todo:
        raise ValueError("outside reservations")
    return out


def describe(data: list) -> dict:
    """Exact quantiles with linear interpolation, including observed zeros."""
    x = [v for v in data if v is not None]
    return dict(
        observed=len(x),
        missing=data.count(None),
        zeros=x.count(0),
        mean=mean(x) if x else None,
        five=np.percentile(x, [0, 25, 50, 75, 100]).tolist() if x else None,
    )


def summary(rows: list) -> dict:
    """Retain starts, calls and cap counts with each set of summaries."""
    return dict(
        starts=len(rows),
        calls=sum(x["calls"] for x in rows),
        capped_starts=sum(x["caps"] > 0 for x in rows),
        caps=sum(x["caps"] for x in rows),
        missing_calls=sum(x["missing_calls"] for x in rows),
        **{k: describe([r[k] for r in rows]) for k in ("total", "first")},
        calls_per_start=describe([r["calls"] for r in rows]),
    )


def outside(rows: list) -> dict:
    """Pair identical starts. Keep both mean and median of within-start deltas."""
    arms = {tag: {r["seed"]: r for r in rows if r["model"] == tag} for tag in ("d4s", "waveb")}
    left, right = arms.values()
    if left.keys() != right.keys() or len(left) * 2 != len(rows):
        raise ValueError("unpaired")
    diff = {}
    for k in ("total", "first", "calls"):
        diff[k] = describe(
            [None if None in (r[k], right[s][k]) else right[s][k] - r[k] for s, r in left.items()]
        )
    return {tag: summary(list(x.values())) for tag, x in arms.items()} | dict(paired=diff)


def initial(rows: list) -> dict:
    """Resample whole roots within source with both original and changed draws attached."""
    keys = sorted(a.w.ORDER, key=lambda k: a.w.sources()[k]["source"])
    data = np.array(
        [
            [[r["total"] for r in rows if r["name"] == k and r["model"] == model] for k in keys]
            for model in ("d4s", "waveb")
        ],
        dtype=float,
    )
    if data.shape != (2, 16, 8):
        raise ValueError("initial census")
    rng = np.random.default_rng(20261216)
    groups = [
        np.array([i for i, k in enumerate(keys) if a.w.sources()[k]["source"] == source])
        for source in sorted({a.w.sources()[k]["source"] for k in keys})
    ]
    draws = np.concatenate([rng.choice(g, (10000, len(g))) for g in groups], axis=1)
    med = np.nanmedian(data[:, draws, :], axis=(2, 3))
    observed = np.nanmedian(data, axis=(1, 2))
    by_root = np.nanmedian(data, axis=2)
    return dict(
        by_root=dict(zip(keys, by_root.T.tolist(), strict=True)),
        lower=int((by_root[1] < by_root[0]).sum()),
        medians=observed.tolist(),
        delta=float(observed[1] - observed[0]),
        intervals=np.nanpercentile(
            [med[0], med[1], med[1] - med[0]], [2.5, 97.5], axis=1
        ).T.tolist(),
    )


def main() -> None:
    """Write no behavioral labels, response text or token summaries to the console."""
    long = narratives()
    result = {"initial": initial([r for r in long if r["turn"] == 1])}
    for bank in ["A", "B"]:
        result[bank] = {
            turn: summary([r for r in long if r["bank"] == bank and r["turn"] == turn])
            for turn in (1, 2)
        }
    for bank, mod in (("direct", c2_direct), ("coupled", c2_coupled)):
        rows = trajectories(bank, mod)
        result[bank] = {
            wf: outside([r for r in rows if wf == "all" or r["workflow"] == wf])
            for wf in ("S", "BI", "all")
        }
        long.extend(rows)
    DEST.mkdir(exist_ok=True, parents=True)
    for name, items in [("history", result), ("metadata", long)]:
        text = json.dumps(items, indent=2, allow_nan=False) + "\n"
        path = DEST / (name + ".json")
        if not path.exists():
            with path.open("x") as f:
                f.write(text)
        if path.read_text() != text:
            raise ValueError("historical drift")
    print("Historical metadata verified")


if __name__ == "__main__":
    main()
