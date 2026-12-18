"""§19.326. Frozen request driver with the prospective compensated split."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import c2_eager as eager
import c2_public_core as c
import c2_public_run as public
import c2_public_v2 as prior
import c2_residual_math as op
import torch
from c2_qual_data import require


class Driver(prior.Driver):
    """Retain the frozen lifecycle, routing, sampling and scoring methods."""

    def __init__(self, engine: Any, runner: Any, tok: Any, adapter: Any) -> None:
        super().__init__(engine, runner, tok, adapter)
        self.coordinates = self.clipped = 0

    @contextmanager
    def intercept(self, b: Any) -> Iterator[None]:
        """Verify actual packed decode and capture the post-cast target and next norm."""
        rows = self.rows
        pr = self.probe
        for rid in b.req_ids:
            require(rid in rows and rid not in pr.retired, "unknown request")
            pr.cases[rid] = rows[rid].case()
            pr.doses[rid] = rows[rid].vector
        self.mixed += int(any(b.is_prefilling_np) and not all(b.is_prefilling_np))
        pulses = eager.Probe._route(pr, b)
        taps = {}
        self.taps = {}
        for j, rid in enumerate(b.req_ids):
            row = rows[rid]
            state = pr.live[rid]
            if state.consumed == len(row.fixture.prompt):
                self.reused += int(state.slot in self.slots)
                self.slots.add(state.slot)
            at = state.consumed - len(row.fixture.prompt) - 1
            event = pr.cases[rid].event
            index = int(b.query_start_loc_np[j])
            if event is not None and event == at:
                require(state.event == event and row.fired == 0, "event")
                row.fired += 1
                if row.arm == "sham":
                    require(not row.vector.any(), "sham")
                    pulses[index] = row.vector
                require((index in pulses) == (row.arm not in ("zero", "plain", "bare")), "route")
            ref = row.fixture.event
            if row.mode == "fixed" and at in ((ref, ref + 1) if ref is not None else (0, 1)):
                prefix = "" if at == (ref or 0) else "next_"
                self.taps[j] = prefix
                taps[index] = (row, prefix)
        if all(rows[r].arm == "bare" for r in b.req_ids):
            require(not pulses, "unhooked")
            yield
            return
        if not taps and not pulses:
            yield
            return
        layers = self.runner.model.language_model.model.layers
        capture = {}

        def change(mod: Any, args: tuple, pair: tuple) -> tuple | None:
            require(
                not capture and pair[0].shape == (b.num_tokens_after_padding, c.WIDTH), "wrong site"
            )
            a, z = pair
            before = a + z
            x, y, n, clipped = op.split(pair, pulses)
            self.coordinates += n
            self.clipped += clipped
            capture["fp32"] = {}
            untouched = torch.ones(a.size(0), device=a.device, dtype=torch.bool)
            if pulses:
                untouched[list(pulses)] = False
                require(
                    torch.equal(a[untouched], x[untouched])
                    and torch.equal(z[untouched], y[untouched]),
                    "inactive split",
                )
            expected = before.clone()
            for i, v in pulses.items():
                expected[i] = (before[i].float() + v.to(a.device)).bfloat16()
                require(torch.equal(x[i], expected[i]), "split target")
                original = a[i].float() + z[i].float()
                actual = x[i].float() + y[i].float()
                require(torch.equal(actual.bfloat16(), expected[i]), "FP32 carry")
                if not v.any():
                    require(torch.equal(original, actual), "zero remainder")
                capture["fp32"][i] = actual
                require(bool(v.any()) == bool((before[i] != expected[i]).any()), "realized dose")
            require(torch.equal(x + y, expected), "arithmetic")
            capture["carry"] = expected
            for i, (row, prefix) in taps.items():
                row.observed[prefix + "sum"] = expected[i].float().cpu()
                row.observed[prefix + "before"] = before[i].float().cpu()
            return (x, y) if pulses else None

        def observe(mod: Any, args: tuple, pair: tuple) -> None:
            norm, carry = pair
            require(
                set(capture) == {"carry", "fp32"} and torch.equal(carry, capture["carry"]),
                "norm carry",
            )
            capture["seen"] = True
            for i, (row, prefix) in taps.items():
                row.observed[prefix + "norm"] = norm[i].float().cpu()
                row.observed[prefix + "carry"] = carry[i].float().cpu()
            for i in pulses:
                for x in (carry[i].float(), capture["fp32"][i]):
                    ref = (
                        x
                        * torch.rsqrt(x.square().mean() + mod.variance_epsilon)
                        * (1 + mod.weight.float())
                    )
                    require(
                        (ref - norm[i].float()).norm() <= 0.02 * ref.norm(), "normalized branch"
                    )

        ha = layers[15].register_forward_hook(change)
        hb = layers[16].input_layernorm.register_forward_hook(observe)
        try:
            yield
            require(capture.get("seen"), "missed norm")
            self.pulses += len(pulses)
        finally:
            ha.remove()
            hb.remove()


def run(path: Path, out: Path, tok: Any, banks: dict) -> list:
    """Bind only the new hook to the pinned single-process engine."""
    base = public.boot(path, tok)
    driver = Driver(base.engine, base.runner, tok, base.adapter)
    require(driver.vocab == base.vocab, "tokenizer mapping")
    inputs = c.fixtures(tok)
    with driver.installed():
        c.save(out, "eager_before", public.parity(driver))
        hand = public.controls(driver, out, inputs, banks)
        hand.extend(public.timing(driver, out, inputs, banks))
        c.save(out, "eager_after", public.parity(driver))
    c.save(
        out,
        "route",
        dict(
            mixed=driver.mixed,
            reused=driver.reused,
            pulses=driver.pulses,
            coordinates=driver.coordinates,
            clipped=driver.clipped,
            preserved=driver.coordinates - driver.clipped,
            started=driver.serial,
            retired=len(driver.probe.retired),
        ),
    )
    return hand
