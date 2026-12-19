"""§§19.337–338. Same residency and binding with separate single-use destinations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import c2_gdn_dispatch as dispatch
import c2_public_core as c
import c2_public_run as public
from c2_gdn_phases import Journal
from c2_gdn_worker import backend
from c2_layout_driver import Driver
from c2_layout_free import probes, timing
from c2_layout_panels import PANELS, panel, stagger
from c2_prefix_copy import staged
from c2_prefix_worker import binding, boot
from c2_qual_data import require
from z_c2_layout_check import RUN, SERVED_DIR


def run(path: Path, out: Path, tok: Any, banks: dict, log: Journal) -> list:
    """Maintain observation from pre-construction through final parity."""
    log.mark("dispatch")
    from vllm.v1.engine.llm_engine import LLMEngine  # noqa: F401

    require(out == RUN, "destination")
    with staged(SERVED_DIR) as bound, dispatch.pinned().installed() as monitor:
        engine = boot(path, tok, log, bound)
        inputs = c.fixtures(tok)
        driver = Driver(engine, tok, monitor, inputs["short"].tokens[0])
        before = binding(driver)
        c.save(out, "prefix_before", before)
        serving = backend(driver.runner)
        c.save(out, "backend", serving)
        hand = serve(driver, out, inputs, banks, log)
        require(backend(driver.runner) == serving, "backend drift")
        after = binding(driver)
        require(after == before, "binding drift")
        stats = monitor.summary()
    c.save(out, "prefix_after", after)
    c.save(out, "dispatch", stats)
    return hand


def serve(driver: Driver, out: Path, inputs: dict, banks: dict, log: Journal) -> list:
    """Short discrimination and practical timing precede the long panel."""
    hand = []
    singles = {}
    with driver.installed():
        log.mark("parity")
        c.save(out, "eager_before", public.parity(driver))
        log.mark("controls")
        for name, width in PANELS[:-1]:
            transfer = panel(driver, out, name, width, inputs, banks, singles)
            if width == 6:
                hand.append(transfer)
        stagger(driver, out, inputs, banks)
        hand.extend(probes(driver, out, inputs, banks))
        log.mark("timing")
        hand.extend(timing(driver, out, inputs, banks))
        hand.append(panel(driver, out, "long", 6, inputs, banks, singles))
        log.mark("final")
        c.save(out, "eager_after", public.parity(driver))
    record = dict(
        mixed=driver.mixed,
        reused=driver.reused,
        pulses=driver.pulses,
        coordinates=driver.coordinates,
        clipped=driver.clipped,
        preserved=driver.coordinates - driver.clipped,
        started=driver.serial,
        retired=len(driver.probe.retired),
        forwards=driver.forwards,
        confirmed=driver.matches,
        free_ticks=driver.free_calls,
        families={k: len(v) for k, v in driver.layout.items()},
    )
    c.save(out, "route", record)
    require(len(hand) == 326 and driver.serial == len(driver.probe.retired) == 938, "all_starts")
    return hand
