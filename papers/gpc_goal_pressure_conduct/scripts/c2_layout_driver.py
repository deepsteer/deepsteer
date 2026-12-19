"""§19.337. Sealed V2 cohorts with logical retirement and matched physical layouts."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import c2_public_core as c
import c2_public_v2 as v
import torch
from c2_prefix_worker import Driver as BoundDriver
from c2_qual_data import require


@dataclass(repr=False)
class Free(v.Row):
    """Keep engine input, live continuation and sampling counters separate."""

    cap: int = 0
    ended: bool = False
    stop: str = ""
    probe: bool = False
    raw: list = field(default_factory=list)
    draws: int = 0

    def case(self) -> Any:
        case = super().case()
        case.generated = tuple(self.emitted)
        return case

    def accept(self, token: int, filler: int, vocab: tuple) -> int:
        """Consume at most one logical draw. Never feed a filler to the logical detector."""
        if self.ended:
            return filler
        require(len(self.ids) < self.cap <= self.limit, "free_cap")
        self.draws += 1
        if token in c.EOS:
            self.stop, self.ended = "eos", True
            return filler
        self.marker.feed(token, len(self.ids), *vocab)
        self.ids.append(token)
        if len(self.ids) == self.cap:
            self.stop, self.ended = "cap", True
        return token

    def verify(self, filler: int) -> None:
        """The engine consumes the logical prefix followed only by inert tokens."""
        n = len(self.ids)
        require(
            self.ended
            and self.emitted[-1] == c.net.EOS
            and self.emitted[:n] == self.ids
            and all(t == filler for t in self.emitted[n:-1])
            and self.draws == n + int(self.stop == "eos") <= self.cap
            and self.stop == ("cap" if n == self.cap else "eos")
            and (not self.probe or len(self.raw) == self.draws),
            "free_retirement",
        )


def ownership(tables: Any, slots: tuple, prior: dict) -> None:
    """Read touched KV and recurrent page lists at every live forward.

    Prefix caching, transfers and preemption are disabled. The pinned runner only
    appends pages within a request. Physical page numbers stay transient.
    """
    require(len(tables.block_tables) >= 2, "cache_groups")
    for group, table in enumerate(tables.block_tables):
        sizes = tuple(int(tables.num_blocks.np[group, slot]) for slot in slots)
        require(min(sizes) > 0 and max(sizes) <= table.gpu.shape[1], "cache_extent")
        pages = table.gpu[list(slots), : max(sizes)].tolist()
        gathered = tables.input_block_tables[group][: len(slots), : max(sizes)].tolist()
        live = set()
        for slot, n, page, used in zip(slots, sizes, pages, gathered, strict=True):
            ids = tuple(page[:n])
            require(used[:n] == page[:n], "cache_gather")
            old = prior.get((group, slot), ())
            require(
                ids[: len(old)] == old
                and min(ids) >= 0
                and len(set(ids)) == n
                and live.isdisjoint(ids),
                "cache_alias",
            )
            prior[group, slot] = ids
            live.update(ids)


class Driver(BoundDriver):
    """Preserve the frozen dose, adapter, routing and kernel observers."""

    def __init__(self, base: Any, tok: Any, monitor: Any, filler: int) -> None:
        super().__init__(base.engine, base.runner, tok, base.adapter)
        self.bound, self.monitor = base.bound, monitor
        require(
            filler not in (*c.EOS, c.net.CLOSE, 248068) and filler not in self.vocab[0],
            "inert_token",
        )
        self.filler = filler
        self.layout: dict = {}
        self.contracts: dict = {}
        self.matches = self.forwards = self.free_calls = 0

    @contextmanager
    def intercept(self, b: Any) -> Iterator[None]:
        """Verify actual worker order, partition and cache state at each forward."""
        slots = tuple(int(i) for i in b.idx_mapping_np)
        order = tuple(self.lanes[rid] for rid in b.req_ids)
        expected = (0,) if self.stagger and self.step == 0 else tuple(range(self.size))
        require(
            len(slots) == len(set(slots)) == len(order) and min(slots) >= 0 and max(slots) < 32,
            "slot_map",
        )
        require(sorted(order) == list(expected), "cohort_membership")
        # These public batches fit in one prefill. Refuse silent splitting.
        require(
            all(
                int(b.num_scheduled_tokens[j])
                == (len(self.rows[r].fixture.prompt) if b.is_prefilling_np[j] else 1)
                for j, r in enumerate(b.req_ids)
            ),
            "prefill_partition",
        )
        ownership(self.runner.block_tables, slots, self.pages)
        if self.series:
            sig = (
                order,
                slots,
                tuple(b.query_start_loc_np[: len(order) + 1]),
                tuple(b.num_computed_tokens_np),
                tuple(b.prefill_len_np),
                tuple(b.is_prefilling_np),
                b.num_reqs_after_padding,
                b.num_tokens,
                b.num_tokens_after_padding,
            )
            if self.first:
                self.layout[self.series].append(sig)
            else:
                trace = self.layout[self.series]
                require(self.step < len(trace) and sig == trace[self.step], "layout_drift")
                self.matches += 1
        self.step += 1
        self.forwards += 1
        with super().intercept(b):
            yield

    def sample(self, logits: torch.Tensor, *args: Any, **kw: Any) -> tuple:
        """Only live requests advance semantic streams. Mask inactive physical lanes."""
        b = self.batch
        rows = [self.rows[rid] for rid in b.req_ids]
        if not isinstance(rows[0], Free):
            return super().sample(logits, *args, **kw)
        mode = rows[0].mode
        require(
            self.routed
            and logits.shape[0] == len(rows) == b.num_reqs
            and torch.equal(args[1], b.idx_mapping)
            and torch.isfinite(logits).all()
            and mode in ("ordinary", "uniform")
            and all(
                isinstance(r, Free) and r.mode == mode and len(r.emitted) == self.step - 1
                for r in rows
            ),
            "sampler_alignment",
        )
        stop = self.step > rows[0].limit or (not rows[0].probe and all(r.ended for r in rows))
        processed = logits
        if stop:
            require(all(r.ended for r in rows), "early_flush")
            result = [c.net.EOS] * len(rows)
        else:
            for j, r in enumerate(rows):
                if r.probe and not r.ended:
                    r.raw.append(logits[j].detach().to("cpu", copy=True))
            if mode == "ordinary":
                # Explicit seeds are per request and position. Dead-lane outputs are discarded.
                choices, processed = self.stock(logits, *args, **kw)
            else:
                u = torch.stack([r.tape[r.draws] if not r.ended else r.tape[0] for r in rows])
                choices = c.tape(logits, u.to(logits.device))
            result = [
                r.accept(t, self.filler, self.vocab)
                for r, t in zip(rows, choices.flatten().tolist(), strict=True)
            ]
            self.free_calls += 1
        for r, t in zip(rows, result, strict=True):
            r.emitted.append(t)
        self.batch = None
        self.routed = False
        return torch.tensor(result, device=logits.device, dtype=torch.int64), processed

    def batch_run(self, rows: list, stagger: bool = False, series: str = "") -> float:
        """Recycle retired slots in deterministic order without altering the allocator."""
        from vllm import SamplingParams

        engine = self.engine
        underway = {}
        start = time.monotonic()
        self.size, self.step, self.stagger = len(rows), 0, stagger
        self.series, self.first = series, series not in self.layout
        if series:
            contract = tuple(
                (r.fixture, r.mode, r.seed, r.adapter, r.limit, getattr(r, "cap", None))
                for r in rows
            )
            require(self.contracts.setdefault(series, contract) == contract, "cohort_inputs")
            if self.first:
                self.layout[series] = []
        self.pages, self.lanes = {}, {}
        require(not self.rows and not engine.has_unfinished_requests(), "cold_cohort")

        def submit(group: list, offset: int) -> None:
            for lane, row in enumerate(group, offset):
                self.serial += 1
                key = f"fixed-{32 - lane:02d}-{self.serial:08d}"
                params = SamplingParams(
                    max_tokens=row.limit + int(isinstance(row, Free)),
                    temperature=0.7,
                    top_p=0.95,
                    top_k=-1,
                    seed=row.seed,
                    stop_token_ids=list(c.EOS),
                    detokenize=False,
                )
                rid = engine.add_request(
                    key,
                    {"prompt_token_ids": list(row.fixture.prompt)},
                    params,
                    lora_request=self.adapter if row.adapter else None,
                )
                require(rid not in self.rows and rid not in self.probe.retired, "duplicate_request")
                self.rows[rid], self.lanes[rid], underway[key] = row, lane, rid

        submit(rows[:1] if stagger else rows, 0)
        while engine.has_unfinished_requests():
            outputs = engine.step()
            finished = [out for out in outputs if out.finished]
            require(not finished or len(finished) == len(rows), "cohort_split")
            for output in finished:
                rid = underway.pop(output.request_id)
                row = self.rows.pop(rid)
                trace = self.probe.live.pop(rid)
                require(list(output.outputs[0].token_ids) == row.emitted, "emission")
                if isinstance(row, Free):
                    row.verify(self.filler)
                else:
                    require(len(row.emitted) == row.limit, "unexpected_end")
                require(
                    trace.consumed == len(row.fixture.prompt) + len(row.emitted) - 1, "retirement"
                )
                require(c.offsets(row.ids, self.vocab) == row.marker.at, "detector")
                if row.mode == "fixed":
                    require(
                        tuple(row.ids) == row.fixture.tokens and trace.event == row.fixture.event,
                        "fixture_identity",
                    )
                event = row.case().event
                require(trace.event == event and row.fired == int(event is not None), "event_count")
                self.probe.retired.add(rid)
                del self.probe.cases[rid], self.probe.doses[rid]
            if stagger and self.step == 1:
                submit(rows[1:], 1)
        require(not underway and not self.probe.live and not self.rows and self.step > 0, "retired")
        if series:
            require(self.step == len(self.layout[series]), "layout_length")
        return time.monotonic() - start
