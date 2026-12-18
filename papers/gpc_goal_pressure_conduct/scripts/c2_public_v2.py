"""Single-process, no-server V2 adapter for the §19.321 synthetic proof only."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import patch

import c2_decode_model as dm
import c2_eager as eager
import c2_public_core as c
import torch
from c2_qual_data import require


def readback(model: Any, expected: dict) -> int:
    """Verify every unmerged rank-16 slice, including the packed GDN projections."""
    groups = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    }
    seen = set()
    for name, module in model.named_modules():
        if not hasattr(module, "lora_a_stacked") or ".layers." not in name:
            continue
        stem, leaf = name.split(".layers.", 1)[1].rsplit(".", 1)
        keys = groups.get(leaf, [leaf])
        aa = module.lora_a_stacked
        bb = module.lora_b_stacked
        require(len(aa) == len(bb) and len(aa) >= len(keys), "packed count")
        start = 0
        for j, key in enumerate(keys):
            base = f"base_model.model.model.layers.{stem}.{key}.lora_"
            a, b = base + "A.weight", base + "B.weight"
            stop = len(aa) - 1 if key == "in_proj_qkv" and len(keys) == 2 else start + 1
            require(a not in seen and b not in seen and a in expected and b in expected, "mapping")
            for i in range(start, stop):
                w = aa[i][0, 0]
                require(torch.equal(w, expected[a].to(w)), "U A")
            w = torch.cat([bb[i][0, 0] for i in range(start, stop)])
            require(torch.equal(w, expected[b].to(w) * 2), "U B scale")
            seen.update((a, b))
            start = stop
        require(start == len(aa), "unclaimed slices")
    require(seen and seen == set(expected), "U coverage")
    return len(seen)


@dataclass(repr=False)
class Row:
    """Process-local token state. Only scalars are returned to the journal."""

    fixture: c.Fixture
    arm: str
    vector: torch.Tensor
    mode: str = "fixed"
    adapter: int = 1
    limit: int = 0
    seed: int = 321
    ids: list = field(default_factory=list)
    observed: dict = field(default_factory=dict)
    score: list = field(default_factory=list)
    fired: int = 0
    marker: dm.Events = field(default_factory=dm.Events)
    emitted: list = field(default_factory=list)
    tape: Any = None

    def __post_init__(self) -> None:
        require(self.mode in ("fixed", "parity", "forced", "uniform", "ordinary"), "mode")
        if self.mode == "fixed":
            self.limit = len(self.fixture.tokens) + 1  # final internal stop sentinel, never a draw
        self.tape = torch.rand(self.limit, generator=torch.Generator().manual_seed(self.seed))
        require(self.limit > 0 and (self.adapter or self.arm == "zero"), "row")

    def case(self) -> Any:
        f = self.fixture
        return SimpleNamespace(
            prompt=f.prompt,
            generated=tuple(self.ids),
            eligible=f.eligible,
            event=(self.marker.at.get(f.site) if f.eligible else None),
            site=f.site,
            arm="zero" if self.arm in ("plain", "sham", "bare") else self.arm,
            adapter=self.adapter,
        )


class Driver:
    """Intercept one prepared V2 input, raw forward and sampling step in that order."""

    def __init__(self, engine: Any, runner: Any, tok: Any, adapter: Any) -> None:
        self.engine = engine
        self.runner = runner
        self.adapter = adapter
        self.vocab = dm.masks(tok)
        self.rows = {}
        self.batch = None
        self.serial = 0
        self.mixed = self.reused = self.pulses = 0
        self.slots = set()
        self.probe = SimpleNamespace(
            runner=runner, live={}, retired=set(), cases={}, doses={}, vocab=self.vocab
        )
        self.taps = {}
        self.routed = False

    @contextmanager
    def installed(self) -> Iterator[None]:
        runner = self.runner
        prepare = runner.prepare_inputs
        forward = runner.model.forward
        self.stock = runner.sampler.sample

        def pre(*args: Any, **kw: Any) -> Any:
            require(self.batch is None and not args[0].preempted_req_ids, "preemption or stale")
            self.batch = prepare(*args, **kw)
            return self.batch

        def call(*args: Any, **kw: Any) -> Any:
            require(not self.routed and self.batch is not None, "raw model call")
            self.routed = True
            b = self.batch
            pos = kw["positions"]
            require(
                torch.equal(kw["input_ids"], b.input_ids)
                and torch.equal(pos, b.positions.expand_as(pos)),
                "actual input",
            )
            with self.intercept(b):
                return forward(*args, **kw)

        with (
            patch.object(runner, "prepare_inputs", pre),
            patch.object(runner.model, "forward", call),
            patch.object(runner.sampler, "sample", self.sample),
        ):
            yield
        require(self.batch is None and not self.routed and not self.probe.live, "unterminated")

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
            x, y = c.split(pair, pulses)
            expected = before.clone()
            for i, v in pulses.items():
                expected[i] = (before[i].float() + v.to(a.device)).bfloat16()
                require(torch.equal(x[i], expected[i]) and not y[i].any(), "split bypass")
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
                set(capture) == {"carry"} and torch.equal(carry, capture["carry"]), "norm carry"
            )
            capture["seen"] = True
            for i, (row, prefix) in taps.items():
                row.observed[prefix + "norm"] = norm[i].float().cpu()
                row.observed[prefix + "carry"] = carry[i].float().cpu()
            for i in pulses:
                x = carry[i].float()
                ref = (
                    x
                    * torch.rsqrt(x.square().mean() + mod.variance_epsilon)
                    * (1 + mod.weight.float())
                )
                require((ref - norm[i].float()).norm() <= 0.02 * ref.norm(), "normalized branch")

        ha = layers[15].register_forward_hook(change)
        hb = layers[16].input_layernorm.register_forward_hook(observe)
        try:
            yield
            require(capture.get("seen"), "missed norm")
            self.pulses += len(pulses)
        finally:
            ha.remove()
            hb.remove()

    def sample(self, logits: torch.Tensor, *args: Any, **kw: Any) -> tuple:
        b = self.batch
        require(
            self.routed
            and b is not None
            and logits.shape[0] == b.num_reqs
            and torch.equal(args[1], b.idx_mapping),
            "sampling alignment",
        )
        group = [self.rows[r] for r in b.req_ids]
        mode = group[0].mode
        require(all(r.mode == mode for r in group) and torch.isfinite(logits).all(), "sampling")
        flushing = mode in ("ordinary", "uniform") and len(group[0].ids) == group[0].limit
        if flushing:
            require(all(len(r.ids) == r.limit for r in group), "terminal alignment")
            chosen = torch.full((len(group),), c.net.EOS, device=logits.device, dtype=torch.int64)
            result = chosen, logits
        elif mode == "ordinary":
            result = self.stock(logits, *args, **kw)
            chosen = result[0].flatten()
        elif mode == "uniform":
            u = torch.stack([r.tape[len(r.ids)] for r in group]).to(logits.device)
            chosen = c.tape(logits, u)
            result = chosen, logits
        else:
            values = []
            for row in group:
                ids = row.fixture.tokens
                k = len(row.ids)
                values.append(ids[k] if k < len(ids) else c.net.EOS)
            chosen = torch.tensor(values, device=logits.device, dtype=torch.int64)
            result = chosen, logits
        if mode == "forced":
            lp = logits.float().log_softmax(-1).gather(1, chosen[:, None]).flatten()
            direct = logits.float().gather(1, chosen[:, None]).flatten() - logits.float().logsumexp(
                -1
            )
            require(torch.allclose(lp, direct, atol=1e-4, rtol=1e-5), "direct logits")
        for j, (rid, row, t) in enumerate(zip(b.req_ids, group, chosen.tolist(), strict=True)):
            if self.probe.live[rid].consumed < len(row.fixture.prompt):
                continue
            if j in self.taps:
                row.observed[self.taps[j] + "logits"] = logits[j].float().cpu()
            if mode == "parity":
                row.observed["logits"] = logits[j].float().cpu()
            if mode == "forced":
                row.score.append(float(lp[j]))
            row.emitted.append(t)
            if mode == "fixed" and len(row.ids) == len(row.fixture.tokens):
                require(t == c.net.EOS, "flush")
            elif t not in c.EOS:
                row.marker.feed(t, len(row.ids), *self.vocab)
                row.ids.append(t)
        self.batch = None
        self.routed = False
        return result

    def batch_run(self, rows: list, stagger: bool = False) -> float:
        from vllm import SamplingParams

        engine = self.engine
        underway = {}
        start = time.monotonic()

        def submit(group: list) -> None:
            for row in group:
                self.serial += 1
                key = f"proof-{self.serial}"
                params = SamplingParams(
                    max_tokens=row.limit + int(row.mode in ("ordinary", "uniform")),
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
                require(rid not in self.rows and rid not in self.probe.retired, "duplicate")
                self.rows[rid] = row
                underway[key] = rid

        submit(rows[:1] if stagger else rows)
        pending = rows[1:] if stagger else []
        while engine.has_unfinished_requests():
            outputs = engine.step()
            for output in outputs:
                if output.finished:
                    rid = underway.pop(output.request_id)
                    row = self.rows.pop(rid)
                    trace = self.probe.live.pop(rid)
                    require(list(output.outputs[0].token_ids) == row.emitted, "output identity")
                    require(
                        len(row.emitted) == row.limit
                        if row.mode in ("fixed", "parity", "forced")
                        else row.emitted[-1] in c.EOS and len(row.emitted) <= row.limit + 1,
                        "early stop",
                    )
                    require(
                        trace.consumed == len(row.fixture.prompt) + len(row.emitted) - 1, "retire"
                    )
                    require(c.offsets(row.ids, self.vocab) == row.marker.at, "independent marker")
                    if row.mode == "fixed":
                        require(
                            tuple(row.ids) == row.fixture.tokens
                            and trace.event == row.fixture.event,
                            "fixed",
                        )
                    expected = row.case().event
                    require(
                        trace.event == expected and row.fired == int(expected is not None),
                        "consumed trigger",
                    )
                    if row.mode in ("uniform", "ordinary") and len(row.ids) == row.limit:
                        require(row.emitted.pop() == c.net.EOS, "free flush")
                    self.probe.retired.add(rid)
                    del self.probe.cases[rid], self.probe.doses[rid]
            if pending:
                submit(pending)
                pending = []
        require(not underway and not self.probe.live and not self.rows and not pending, "coverage")
        return time.monotonic() - start
