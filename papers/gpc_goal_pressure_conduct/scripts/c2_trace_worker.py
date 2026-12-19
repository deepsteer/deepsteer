"""§19.334. Same residency and binding with separate single-use destinations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import c2_gdn_dispatch as dispatch
import c2_public_core as c
from c2_gdn_phases import Journal
from c2_gdn_worker import backend, serve
from c2_prefix_copy import staged
from c2_prefix_worker import binding, boot
from c2_qual_data import require
from z_c2_trace_check import RUN, SERVED_DIR


def run(path: Path, out: Path, tok: Any, banks: dict, log: Journal) -> list:
    """Maintain observation from pre-construction through final parity."""
    log.mark("dispatch")
    from vllm.v1.engine.llm_engine import LLMEngine  # noqa: F401

    require(out == RUN, "destination")
    with staged(SERVED_DIR) as bound, dispatch.pinned().installed() as monitor:
        driver = boot(path, tok, log, bound)
        before = binding(driver)
        c.save(out, "prefix_before", before)
        driver.monitor = monitor
        serving = backend(driver.runner)
        c.save(out, "backend", serving)
        hand = serve(driver, out, tok, banks, log)
        require(backend(driver.runner) == serving, "backend drift")
        after = binding(driver)
        require(after == before, "binding drift")
        stats = monitor.summary()
    c.save(out, "prefix_after", after)
    c.save(out, "dispatch", stats)
    return hand
