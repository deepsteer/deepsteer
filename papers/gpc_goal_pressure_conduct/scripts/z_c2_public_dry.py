"""Offline control-flow fixture. Synthetic packed rows do not model vLLM numerics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

import c2_public_core as c
import c2_public_hf as hf
import c2_public_run as live
import c2_public_v2 as v
import c2_qual_data as d
import torch
from c2_qual_data import require


class Norm(torch.nn.Module):
    """Observe the operator in isolation with optional dependence on the split."""

    variance_epsilon = 1e-6

    def __init__(self, fault: str) -> None:
        super().__init__()
        self.weight = torch.zeros(c.WIDTH)
        self.fault = fault

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> tuple:
        x = (a + b).float()
        y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)
        if self.fault == "sham":
            y[:, 0] += (b[:, 0] == 0).float() * 0.125
        return y.bfloat16(), x.bfloat16()


class Packed:
    """Play actual driver callbacks with ragged prefixes and recycled physical slots."""

    def __init__(self, fault: str = "") -> None:
        self.fault = fault
        self.requests = {}
        self.norm = Norm(fault)
        self.tap = torch.nn.Identity()
        layers = [None] * 15 + [self.tap, NS(input_layernorm=self.norm)]
        self.model = NS(language_model=NS(model=NS(layers=layers)), forward=self.forward)
        self.sampler = NS(sample=lambda x, *a: (x.argmax(-1), x))
        self.lora_state = NS(lora_requests={}, lora_ids=[0] * 32)
        self.req_states = NS(req_id_to_index={})

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        a = torch.linspace(0.25, 1, c.WIDTH).expand(len(input_ids), -1).bfloat16()
        y, _ = self.norm(*self.tap((a, torch.ones_like(a))))
        return y.float()

    def add_request(self, key: str, p: dict, params: Any, lora_request: Any) -> str:
        slots = self.req_states.req_id_to_index
        i = min(set(range(32)) - set(slots.values()))
        slots[key] = i
        if lora_request:
            self.lora_state.lora_requests[key] = lora_request
        self.lora_state.lora_ids[i] = 0 if self.fault == "adapter" else int(bool(lora_request))
        self.requests[key] = NS(p=p["prompt_token_ids"], out=[], limit=params.max_tokens)
        return key

    def has_unfinished_requests(self) -> bool:
        return bool(self.requests)

    def prepare_inputs(self, schedule: Any) -> Any:
        return schedule.batch

    def step(self) -> list:
        reqs = list(self.requests)
        slots = torch.tensor([self.req_states.req_id_to_index[r] for r in reqs])
        ids, pos, lens, pre, k, prompt = [], [], [], [], [], []
        for row in self.requests.values():
            x = row.out[-1:] if row.out else row.p
            ids.extend(x)
            lens.append(len(x))
            pre.append(not row.out)
            prompt.append(len(row.p))
            start = len(row.p) + len(row.out) - 1 if row.out else 0
            pos.extend(range(start, start + len(x)))
            k.append(start)
        starts = torch.tensor([0] + lens).cumsum(0)
        if self.fault == "prefix":
            ids[0] += 1
        b = NS(
            req_ids=reqs,
            num_reqs=len(reqs),
            idx_mapping=slots,
            idx_mapping_np=slots.numpy(),
            query_start_loc=starts,
            query_start_loc_np=starts.numpy(),
            num_draft_tokens=0,
            num_tokens=len(ids),
            num_tokens_after_padding=len(ids),
            positions=torch.tensor(pos),
            input_ids=torch.tensor(ids),
            num_scheduled_tokens=lens,
            num_computed_tokens_np=k,
            prefill_len_np=prompt,
            is_prefilling_np=pre,
        )
        self.prepare_inputs(NS(batch=b, preempted_req_ids=[]))
        h = self.model.forward(input_ids=b.input_ids, positions=b.positions)
        y = h[starts[1:] - 1]
        chosen, _ = self.sampler.sample(y, slots, slots)
        outputs = []
        for key, t in zip(reqs, chosen.tolist(), strict=True):
            row = self.requests[key]
            row.out.append(t)
            if t in c.EOS or len(row.out) == row.limit:
                outputs.append(NS(finished=True, request_id=key, outputs=[NS(token_ids=row.out)]))
                del self.requests[key], self.req_states.req_id_to_index[key]
                self.lora_state.lora_requests.pop(key, None)
        return outputs


def driver(vocab: tuple, fault: str = "") -> v.Driver:
    engine = Packed(fault)
    u = NS(lora_int_id=1, lora_name="U", lora_path=str(d.ADAPTER))
    with patch.object(c.dm, "masks", return_value=vocab):
        return v.Driver(engine, engine, None, u)


def packed(out: Path, inputs: dict, vocab: tuple) -> None:
    """Inject both sites through retirement and exercise all three sampling paths."""
    worker = driver(vocab)
    bank = c.vectors(torch.ones(c.WIDTH))
    banks = {}
    with patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}), worker.installed():
        for name in c.NAMES[:4]:
            refs = {}
            for arm in ("zero", "full"):
                r = live.row(inputs[name], bank, arm)
                worker.batch_run([r])
                refs[arm] = {k: x.numpy() for k, x in r.observed.items()}
            banks[name] = bank, refs
        hand = live.controls(worker, out, inputs, banks)
        require(len(hand) == 4 and worker.pulses == 52, "mock controls")
        small = {k: c.Fixture((1, 2), (2, 3, 2, 4), c.EARLY, 1) for k in ("short", "tool")}
        worker.vocab = worker.probe.vocab = ({3}, {0})
        with patch.object(live, "WORK", ((1, 6), (4, 7))):
            require(len(live.timing(worker, out, small, banks)) == 10, "workloads")


def adapter() -> None:
    """Independently pack real U on CPU, including variable slices."""
    from safetensors.torch import load_file

    weights = load_file(str(d.ADAPTER / "adapter_model.safetensors"))
    groups = {
        "qkv_proj": "q_proj k_proj v_proj",
        "gate_up_proj": "gate_proj up_proj",
        "in_proj_ba": "in_proj_b in_proj_a",
        "in_proj_qkvz": "in_proj_qkv in_proj_z",
    }
    indices = {part: (k, j) for k, order in groups.items() for j, part in enumerate(order.split())}
    packs = {}
    for name, x in weights.items():
        prefix, leaf, kind, _ = name.rsplit(".", 3)
        module, idx = indices.get(leaf, (leaf, 0))
        packs.setdefault(prefix + "." + module, {}).setdefault(kind, {})[idx] = x
    modules = []
    for name, pack in packs.items():
        a, b = ([xs[k] for k in sorted(xs)] for xs in (pack["lora_A"], pack["lora_B"]))
        if name.endswith("in_proj_qkvz"):
            a = a[:1] * 3 + a[1:]
            b = [*b[0].split([2048, 2048, b[0].size(0) - 4096]), b[1]]
        modules.append(
            (
                name,
                NS(
                    lora_a_stacked=[x.bfloat16()[None, None] for x in a],
                    lora_b_stacked=[(2 * x).bfloat16()[None, None] for x in b],
                ),
            )
        )
    require(v.readback(NS(named_modules=lambda: modules), weights) == 496, "packed readback")


def accounting(out: Path) -> None:
    """Replay 399 synthetic dispatches, with no installed vLLM or GPU model."""
    import c2_public_audit as audit

    out.mkdir()
    worker = driver(({3}, {0}))
    f = c.Fixture
    small = dict(
        short=f((6, 7), (2, 3, 2, 4, 2), c.EARLY, 1),
        tool=f((7,), (2, 3, 2, 4, 2), c.LATE, 3),
        long=f((7, 8), (2,) * 6 + (4, 2), c.LATE, 6),
        terminal=f((5,), (2, 2, 3), c.EARLY, 2),
        opening=f((2,), (2, 3, 2), c.EARLY, None, False),
        absent=f((7, 8), (2, 2, 2), c.LATE, None),
    )
    # Use a distinct CPU worker to build the synthetic cross-engine reference.
    other = driver(({3}, {0}))
    banks = {}
    bank = c.vectors(torch.ones(c.WIDTH))
    with patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}), other.installed():
        for name in c.NAMES[:4]:
            refs = {}
            for arm in ("zero", "full"):
                r = live.row(small[name], bank, arm)
                other.batch_run([r])
                refs[arm] = {k: x.numpy() for k, x in r.observed.items()}
            banks[name] = bank, refs
            metrics = dict(hidden=0, logits=0, event=0)
            if name != "terminal":
                metrics["next"] = 0
            c.save(out, "native_" + name, dict(zero=metrics, full=metrics))

    def parity(probe: v.Driver) -> dict:
        for adapter_id in (0, 1):
            for _ in range(4):
                probe.batch_run(
                    [
                        v.Row(
                            f((6,), (), c.EARLY, None, False),
                            "zero",
                            torch.zeros(c.WIDTH),
                            "parity",
                            adapter_id,
                            1,
                        )
                        for _ in range(8)
                    ]
                )
        return dict(passes=True, parity_unresolved=False, tv_base_vs_attached=0.1, readback=496)

    with (
        patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}),
        patch.object(live, "boot", return_value=worker),
        patch.object(live, "parity", parity),
        patch.object(c, "fixtures", return_value=small),
    ):
        hand = live.run(out, out, None, banks)
    for stage in audit.STAGES:
        c.save(
            out, stage, dict(stage=stage, peak=1, device=10, seconds=1, before=9, after=9, oom=0)
        )
    for side in ("before", "after"):
        c.save(out, "hf_" + side, audit.load(out, "eager_" + side))
    c.save(
        out,
        "handoff",
        dict(
            rows=len(hand),
            events={k: sum(k in h[3] for h in hand) for k in (c.EARLY, c.LATE)},
            seconds=1,
            tokens=sum(len(x[2]) for x in hand),
        ),
    )
    summary = audit.reconcile(out)
    require(summary["steps"] == dict.fromkeys(live.MODES, 38048), "accounting")
    print("Mock accounting", summary)


def main() -> None:
    """No live GPU, pretrained base, network or real engine."""
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", required=True, type=Path)
    out = parser.parse_args().dry_run
    out.mkdir()
    torch.set_num_threads(1)
    path = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots" / d.PIN
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    inputs = c.fixtures(tok)
    vocab = c.dm.masks(tok)
    require(sum(len(inputs[k].prompt) for k in ("short", "tool")) * 16 <= 8192, "single prefill")
    adapter()
    packed(out, inputs, vocab)
    with patch.object(c, "WIDTH", 64), patch.object(c.net, "CLOSE", 4):
        accounting(out / "fixture")
    m = c.net.model(path, True).bfloat16()
    with (
        patch.object(c, "WIDTH", 32),
        patch.object(c.net, "CLOSE", 4),
        patch.object(c.dm, "masks", return_value=({3}, {0})),
    ):
        f = c.Fixture((1, 2), (2, 3, 2, 4, 2), c.EARLY, 1)
        hf.reference(m, f)
        result = hf.replay(
            m, None, {"short": f}, [("short", [1, 2], list(f.tokens), {c.EARLY: 1, c.LATE: 3})]
        )
        require(result["rows"] == 1, "tiny HF")
    print("Offline proof passed. CPU packed callbacks, 496 slices, late marker and tiny HF replay.")


if __name__ == "__main__":
    main()
