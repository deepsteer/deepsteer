"""Split the CI test set into stable shards (``DEEPSTEER_TEST_SHARD=i/n``; CI's matrix sets it).

A test's shard comes from a hash of its node id, so every pytest-xdist worker deselects the same
tests and a test keeps its shard as other tests are added. Unset, nothing is deselected.

The heavy tests listed in ``shard_weights.json`` (their measured seconds) are placed first, longest
first, each on the least-loaded shard, so no shard carries a cluster of slow tests (the hash alone
put 249 s on one shard and 80 s on another, 2026-11-28). The placement depends only on that file and
the collected node ids, so every worker and every shard computes the same split.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ENV = "DEEPSTEER_TEST_SHARD"
WEIGHTS = Path(__file__).with_name("shard_weights.json")


def weights(path: Path = WEIGHTS) -> dict[str, float]:
    """The heavy tests' measured seconds; empty if the file is absent."""
    return json.loads(path.read_text())["seconds"] if path.exists() else {}


def assign(nodeids: list[str], n: int, w: dict[str, float] | None = None) -> dict[str, int]:
    """Each node id's shard: the weighted ones longest first onto the least-loaded shard (ties to
    the lowest index), the rest by hash."""
    w = weights() if w is None else w
    load = [0.0] * n
    out: dict[str, int] = {}
    for x in sorted((x for x in set(nodeids) if x in w), key=lambda x: (-w[x], x)):
        i = min(range(n), key=lambda k: (load[k], k))
        out[x] = i
        load[i] += w[x]
    for x in nodeids:
        if x not in out:
            out[x] = shard_of(x, n)
    return out


def parse(spec: str) -> tuple[int, int]:
    """Parse ``"i/n"`` into ``(i, n)`` with ``0 <= i < n``.

    Args:
        spec: The shard spec, e.g. ``"0/2"``.

    Returns:
        The shard index and the shard count.
    """
    i, n = (int(x) for x in spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"{ENV}={spec!r}: need 0 <= i < n")
    return i, n


def shard_of(nodeid: str, n: int) -> int:
    """Return the shard (0..n-1) that owns a test node id."""
    return int(hashlib.blake2b(nodeid.encode(), digest_size=8).hexdigest(), 16) % n


def split(nodeids: list[str], spec: str | None) -> tuple[list[str], list[str]]:
    """Split node ids into (kept, deselected) for a shard spec; ``None`` keeps everything."""
    if not spec:
        return list(nodeids), []
    i, n = parse(spec)
    owner = assign(nodeids, n)
    keep = [x for x in nodeids if owner[x] == i]
    return keep, [x for x in nodeids if owner[x] != i]


def spec_from_env() -> str | None:
    """Return the shard spec from the environment, or ``None``."""
    return os.environ.get(ENV) or None
