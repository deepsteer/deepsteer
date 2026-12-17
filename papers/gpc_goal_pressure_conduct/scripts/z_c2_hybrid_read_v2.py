"""§19.293. Separate calibration journal over the sealed hybrid bank. No retries."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import c2_hybrid_calibration as instrument
import z_c2_hybrid_read as parent
from z_c2_hybrid_check import sha

HOME = parent.audit.HOME
OUT = HOME / "read_v2"
PIN = parent.d.GPC / "data/c2_frozen_hybrid_read_v2.json"
SEED = "20261216|c2|hybrid|calibration-v2"
V1 = "73eb9666e2cc9da60f2c094a384111acf56c82fec711f6fbaf6b9d560b0b4ba8"
STOP = "5e3457a240be725c68ec055e5920ba014924fb80025c351c3bfb6add3b499313"


def archive() -> None:
    """Keep the original control failure immutable and separate from every new call."""
    manifest = HOME / "ln9uuibn_audit/evidence.sha256"
    if manifest.is_symlink() or sha(manifest) != STOP or sha(parent.PIN) != V1:
        raise ValueError("original registration or stop drift")
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = HOME / name
        if path.is_symlink() or sha(path) != digest:
            raise ValueError("original evidence drift")
    if parent.OUT.is_symlink() or {p.name for p in parent.OUT.iterdir()} != {
        "controls.jsonl",
        "controls.sha256",
    }:
        raise ValueError("original journal changed")


def fingerprint() -> dict:
    """Require the verified v1 acquisition, CLI and wrapper before binding any v2 work."""
    archive()
    parent.ready()
    tasks, key = instrument.controls()
    counts = instrument.coverage(tasks, key)
    files = [
        "scripts/c2_hybrid_calibration.py",
        "scripts/z_c2_hybrid_read_v2.py",
        "scripts/z_c2_hybrid_results.py",
        "scripts/c2_hybrid_tables.py",
        "../../tests/scripts/test_c2_hybrid_read_v2.py",
    ]
    return dict(
        registration="4981eac8",
        acquisition=parent.audit.PIN,
        uuid=parent.audit.UUID,
        receipt=sha(parent.audit.RECEIPT),
        predecessor=V1,
        stop=STOP,
        seed=SEED,
        model=parent.ROUTE.model,
        effort=parent.ROUTE.effort,
        cli=parent.ROUTE.cli,
        flags=parent.direct.FLAGS,
        fields=counts,
        prompts=[
            dict(tag=t, id=i, sha256=parent.d.digest(p), expected=key[t, i]) for t, i, p in tasks
        ],
        sha256={k: sha(parent.d.GPC / k) for k in files},
    )


def ready() -> None:
    """Fail closed on any change to the bank, predecessor, routing or instrument."""
    if (
        not __debug__
        or PIN.is_symlink()
        or OUT.is_symlink()
        or OUT.resolve() == parent.OUT.resolve()
        or fingerprint() != parent.audit.obj(PIN)
    ):
        raise ValueError("successor drift or journal alias")


@contextmanager
def journal() -> Iterator[None]:
    """Reuse the pinned one-shot implementation in its own single-process CLI invocation."""
    with patch.multiple(parent, OUT=OUT, PIN=PIN, SEED=SEED, ins=instrument, gate=instrument.gate):
        yield


def verify(part: str) -> dict:
    """Never render a subject before replay of all perfect, sealed successor controls."""
    if part not in ("controls", "subjects", "audit"):
        raise ValueError("unknown phase")
    ready()
    tasks, key = instrument.controls()
    if part == "controls":
        OUT.mkdir(exist_ok=False)
    with journal():
        parent.phase("controls", tasks, key, part == "controls")
    if part == "controls":
        return {}
    ready()
    with journal():
        parent.sealed("controls", False)
        answers = parent.phase("subjects", parent.subjects(), None, part == "subjects")
        parent.sealed("controls", False)
        parent.sealed("subjects", False)
    ready()
    return answers


def accounting_reader() -> SimpleNamespace:
    """Bind the unchanged offline accounting to v2. Never issue calls or write a seal."""

    def replay(part: str) -> dict:
        if part != "audit":
            raise ValueError("offline replay only")
        return verify("audit")

    def sealed(part: str, live: bool) -> None:
        if live or part not in ("controls", "subjects"):
            raise ValueError("existing seals only")
        with journal():
            parent.sealed(part, False)

    return SimpleNamespace(
        verify=replay,
        sealed=sealed,
        d=parent.d,
        ins=instrument.original,
        recital=parent.recital,
        rows=parent.rows,
        brief=parent.brief,
        audit=parent.audit,
    )


def main() -> None:
    """Freeze or preflight offline. Both live modes require a separate lead release."""
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "preflight", "controls", "subjects", "audit"])
    part = parser.parse_args().mode
    if part in ("freeze", "preflight"):
        if OUT.exists() or OUT.is_symlink():
            raise ValueError("prior successor run")
        if part == "freeze":
            spec = fingerprint()
            with PIN.open("x") as stream:
                json.dump(spec, stream, indent=2)
                stream.write("\n")
        ready()
    else:
        verify(part)
    print(part, "passed", parent.ROUTE)


if __name__ == "__main__":
    main()
