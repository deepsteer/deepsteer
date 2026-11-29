"""CI shards (tests/sharding.py)."""

from __future__ import annotations

import pytest

from tests import sharding

IDS = [f"tests/m{k % 7}.py::test_{k}" for k in range(500)]


def test_shards_partition_the_tests():
    # assert no test is dropped or run twice across the shards (the failure that hides a red test)
    parts = [sharding.split(IDS, f"{i}/3")[0] for i in range(3)]
    flat = [x for p in parts for x in p]
    assert sorted(flat) == sorted(IDS)
    assert len(set(flat)) == len(IDS)
    assert all(len(p) > 100 for p in parts)


def test_unset_keeps_everything_and_bad_specs_raise():
    assert sharding.split(IDS, None) == (IDS, [])
    for bad in ("2/2", "-1/2", "1"):
        with pytest.raises(ValueError):
            sharding.parse(bad)


def test_shard_is_stable_across_runs():
    # assert the shard comes from the node id alone (not hash() salting or list position)
    assert sharding.shard_of("tests/x.py::test_a", 2) == sharding.shard_of("tests/x.py::test_a", 2)
    assert sharding.split(IDS[::-1], "0/2")[0] == sharding.split(IDS, "0/2")[0][::-1]


def test_heavy_tests_spread_longest_first_and_the_split_stays_a_partition():
    # most probable failure: the weighted placement drops or doubles a test, or depends on list
    # order, so two xdist workers of one shard disagree on what it owns
    w = {f"tests/heavy.py::test_{k}": float(50 - k) for k in range(12)}
    ids = list(w) + IDS
    parts = [sharding.split(ids, f"{i}/4")[0] for i in range(4)]
    flat = [x for p in parts for x in p]
    assert sorted(flat) == sorted(ids) and len(set(flat)) == len(ids)
    owner = sharding.assign(ids, 4, w)
    assert owner == sharding.assign(ids[::-1], 4, w)
    load = [sum(v for k, v in w.items() if owner[k] == i) for i in range(4)]
    assert max(load) - min(load) <= max(w.values()) / 2


def test_the_committed_weights_balance_the_ci_shards():
    # most probable failure: the weights file is stale or unread, and one shard again carries the
    # slow cluster (249 s against 80 s on 2026-11-28)
    import re
    from pathlib import Path

    ci = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text()
    n = len(re.search(r"shard: \[([^\]]*)\]", ci).group(1).split(","))  # CI's shard count
    w = sharding.weights()
    assert w, "tests/shard_weights.json is missing"
    owner = sharding.assign(list(w), n, w)
    load = [sum(v for k, v in w.items() if owner[k] == i) for i in range(n)]
    assert max(load) <= max(1.1 * (sum(load) / n), max(w.values()))
