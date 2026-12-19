"""§19.337. Isolated CPU rehearsal with no model forward or request text."""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Iterator
from unittest.mock import patch
from zipfile import ZipFile

import c2_layout_audit as audit
import c2_layout_pod as pod
import c2_layout_worker as worker
import c2_public_core as c
import c2_public_v2 as v
import torch
import z_c2_gdn_dry as dry
import z_c2_prefix_dry as previous
import z_c2_public_dry as public
from c2_gdn_phases import Journal, plan
from c2_layout_driver import Driver
from c2_qual_data import PIN, require
from c2_trace_sites import WHEEL
from z_c2_residual_dry import Unrounded


def scheduler(wheel: Path) -> dict:
    """Extract only the two pinned, model-free V2 order primitives."""
    name = "vllm.v1.worker.gpu.model_runner"
    with ZipFile(wheel) as archive:
        raw = archive.read(name.replace(".", "/") + ".py")
    require(hashlib.sha256(raw).hexdigest() == WHEEL[name], "runner pin")
    tree = ast.parse(raw)
    (runner,) = (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GPUModelRunner")
    (sort,) = (
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "sort_batch_req_ids"
    )
    (finish,) = (
        n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == "finish_requests"
    )
    ns: dict = {}
    exec(compile(ast.Module(body=[sort, finish], type_ignores=[]), "<pinned>", "exec"), ns)
    return ns


class Engine(public.Packed):
    """Run the existing arithmetic stand-in through the V2 slot allocation order."""

    def __init__(self) -> None:
        with patch.object(public, "Norm", Unrounded):
            super().__init__()
        self.order: dict = {}
        self.available = list(range(32))
        self.block_tables = NS(
            num_blocks=NS(np=torch.ones(2, 32, dtype=torch.int).numpy()),
            block_tables=[NS(gpu=torch.arange(1, 33)[:, None]) for _ in range(2)],
        )
        self.sampler.sample = self.stock

    def stock(self, x: torch.Tensor, *args: Any) -> tuple:
        """Force heterogeneous early exits, with paired natural events in the other lanes."""
        pos = len(next(iter(self.requests.values())).out)
        stream = getattr(self, "stream", (2, 3, 2, c.net.CLOSE))
        ids = [c.net.EOS if pos >= 8 + (i // 2) % 4 else stream[pos % 4] for i in range(len(x))]
        return torch.tensor(ids), x

    def add_request(self, key: str, p: dict, params: Any, lora_request: Any) -> str:
        slot = self.available.pop()
        self.requests[key] = NS(p=p["prompt_token_ids"], out=[], limit=params.max_tokens)
        self.req_states.req_id_to_index[key] = slot
        if lora_request:
            self.lora_state.lora_requests[key] = lora_request
        self.lora_state.lora_ids[slot] = int(bool(lora_request))
        return key

    def prepare_inputs(self, schedule: Any) -> Any:
        b = super().prepare_inputs(schedule)
        b.num_reqs_after_padding = b.num_reqs
        self.block_tables.input_block_tables = [
            table.gpu[b.idx_mapping] for table in self.block_tables.block_tables
        ]
        return b

    def step(self) -> list:
        keys = list(self.requests)
        if self.order:
            lens = {k: 1 if v.out else len(v.p) for k, v in self.requests.items()}
            seq = self.order["sort_batch_req_ids"](lens, {}, 1)
            self.requests = {k: self.requests[k] for k in seq}
        slots = self.req_states.req_id_to_index.copy()
        finished = super().step()
        self.requests = {k: self.requests[k] for k in keys if k in self.requests}
        retired = {o.request_id for o in finished}
        if self.order:
            self.order["finish_requests"](
                NS(pooling_runner=None, _remove_request=lambda k: self.available.append(slots[k])),
                NS(finished_req_ids=retired, preempted_req_ids=set()),
            )
        else:
            self.available.extend(slots[k] for k in sorted(retired))
        return finished


class Simulated(Driver):
    """A deterministic timing stub, never a real rate measurement."""

    def batch_run(self, *a: Any, **kw: Any) -> float:
        super().batch_run(*a, **kw)
        return self.step / 100


class Monitor(dry.MockDispatch):
    @contextmanager
    def installed(self) -> Iterator:
        yield self

    def summary(self) -> dict:
        n = 152 * self.count
        return dict(
            lookups=n,
            launches=n,
            served=n,
            attached=self.count,
            split_k=1,
            block_k=256,
            tuning=worker.dispatch.DIGEST,
        )


def parity(driver: Driver) -> dict:
    for adapter in (0, 1):
        for _ in range(4):
            driver.batch_run(
                [
                    v.Row(
                        c.Fixture((6,), (), c.EARLY, None, False),
                        "zero",
                        torch.zeros(c.WIDTH),
                        "parity",
                        adapter,
                        1,
                    )
                    for _ in range(8)
                ]
            )
    return dict(passes=True, parity_unresolved=False, tv_base_vs_attached=0.1, readback=496)


def fixtures() -> dict:
    """Keep every real offset and the full long decode loop on inert inputs."""
    f = c.Fixture
    return dict(
        short=f((6, 7), (2, 3, 2, 4, 2), c.EARLY, 1),
        tool=f((7, 8, 9), (2, 3, 2, 4, 2, 3), c.LATE, 3),
        terminal=f((5, 6), (2, 2, 3), c.EARLY, 2),
        long=f((7, 8), (2, 3) + (2,) * 4092 + (4, 2), c.LATE, 4094),
        opening=f((5, 8), (2, 3, 2), c.EARLY, None, False),
        absent=f((7, 8), (2, 2, 2, 2), c.LATE, None),
    )


def stage(out: Path, wheel: Path, inputs: dict, tok: Any, vocab: tuple) -> None:
    """Use real boot metadata and verified served U around mock engine calls."""
    folder = out.parent / "run_r6_served"
    source = Engine()
    source.order = scheduler(wheel)
    source.stream = inputs["tool"].tokens[:4]
    log = Journal(out, "serve")
    for name in plan("serve")[:3]:
        log.mark(name)
    binding = {}

    def boot(path: Path, tokenizer: Any, marks: Journal, bound: Any) -> Any:
        binding.update(previous.pinned.exercise(wheel, bound))
        with patch.object(c, "WIDTH", 2560):
            req, receipt = previous.construct(bound, wheel)
        require(receipt == binding, "dry load")
        marks.mark("construct")
        marks.mark("bind")
        return NS(engine=source, runner=source, adapter=req, bound=bound)

    def bind(driver: Driver) -> dict:
        with patch.object(c, "WIDTH", 2560):
            req, receipt = previous.construct(driver.bound, wheel)
        require(req.lora_path == driver.adapter.lora_path and receipt == binding, "dry bind")
        return receipt

    bank = c.vectors(torch.ones(c.WIDTH))
    refs = {k: {f: torch.ones(c.WIDTH) for f in c.FIELDS} for k in ("zero", "full")}
    banks = {k: (bank, refs) for k in ("short", "tool", "long", "terminal")}
    for name in banks:
        vals = dict(hidden=0, logits=0, event=0)
        if name != "terminal":
            vals["next"] = 0
        c.save(out, "native_" + name, dict(zero=vals, full=vals))
    backend = dict(prefill="triton", decode="triton", targets=12, wrappers=152)
    modules = {"vllm": NS(SamplingParams=NS), "vllm.v1.engine.llm_engine": NS(LLMEngine=NS)}
    with (
        patch.dict(sys.modules, modules),
        patch.object(worker, "RUN", out),
        patch.object(worker, "SERVED_DIR", folder),
        patch.object(worker, "boot", boot),
        patch.object(worker, "binding", bind),
        patch.object(worker, "backend", return_value=backend),
        patch.object(worker, "Driver", Simulated),
        patch.object(worker.public, "parity", parity),
        patch.object(worker.dispatch, "pinned", return_value=Monitor()),
        patch.object(c, "fixtures", return_value=inputs),
        patch.object(c.dm, "masks", return_value=vocab),
    ):
        hand = worker.run(Path(PIN), out, tok, banks, log)
    for step in plan("serve")[-3:]:
        log.mark(step)
    require(not folder.exists() and len(source.available) == 32, "cold release")
    for stage in audit.STAGES:
        if stage != "serve":
            journal = Journal(out, stage)
            for step in plan(stage):
                journal.mark(step)
        c.save(
            out, stage, dict(stage=stage, peak=1, device=10, seconds=1, before=9, after=9, oom=0)
        )
    for side in ("before", "after"):
        c.save(out, "hf_" + side, audit.load(out, "eager_" + side))
    for k, p, ids, at in hand:
        require(tuple(p) == inputs[k].prompt and c.offsets(ids, vocab) == at, "handoff IDs")
    c.save(
        out,
        "handoff",
        dict(
            rows=len(hand),
            events={k: sum(k in h[3] for h in hand) for k in (c.EARLY, c.LATE)},
            seconds=1,
            tokens=sum(len(h[1]) + len(h[2]) for h in hand),
        ),
    )
    result = audit.reconcile(out, c.WIDTH)
    print("Synthetic layout accounting only", result["started"], result["rows"], result["matched"])


def main(out: Path, wheel: Path) -> None:
    """Exercise production hooks on public tokens with no language model execution."""
    from transformers import AutoTokenizer

    torch.set_num_threads(1)
    out.mkdir()
    dry.adapter()
    print("BF16 checks", dry.verify.boundaries(), dry.verify.doses())
    path = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots" / PIN
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    inputs = c.fixtures(tok)
    packed = [width * len(inputs[key].prompt) for key, width in worker.PANELS]
    packed.append(16 * sum(len(inputs[key].prompt) for key in ("short", "tool")))
    packed.append(1 + sum(len(inputs[key].prompt) for key in ("opening", "absent")))
    require(max(packed) <= 8192, "prompt budget")
    # Retain real prompts and offsets. Encode the three fixed output symbols
    # in the mock 64-column vocabulary so forced score gathering stays real.
    mock = fixtures()
    for key, f in inputs.items():
        require(
            f.event == mock[key].event and len(f.tokens) == len(mock[key].tokens), "fixture map"
        )
        mock[key] = replace(f, tokens=mock[key].tokens)
    with patch.object(c, "WIDTH", 64), patch.object(c.net, "CLOSE", 4):
        stage(out, wheel, mock, tok, ({3}, {0}))
    with (
        patch.object(dry.release, "pod", pod),
        patch.object(dry.release, "fixture", dry.LoggedFixture(out / "processes")),
    ):
        dry.release.exercise(out / "processes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    main(args.dry_run, args.wheel)
