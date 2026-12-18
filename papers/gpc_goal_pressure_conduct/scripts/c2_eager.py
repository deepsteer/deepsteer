"""In-process eager V2 proof for fixed public probes. No server or experiment entry point."""

from __future__ import annotations

import importlib.metadata as md
import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import c2_qual_data as d
import c2_qual_model as net
import numpy as np
import torch
from c2_decode_model import Events, masks
from c2_decode_rules import SITES
from c2_qual_data import require
from z_c2_native_check import FROZEN, sha


def trusted_doses(folder: Path, seal: str) -> dict[str, torch.Tensor]:
    """Use an independently reconciled survivor seal, never request-supplied tensors."""
    from c2_native_replay import check_controls, decision

    require(folder.name in SITES and sha(folder / "seal.json") == seal, "site seal")
    files = json.loads((folder / "seal.json").read_text())
    require(
        set(files) == {p.name for p in folder.iterdir() if p.is_file()} - {"seal.json"}
        and all(sha(folder / f) == h for f, h in files.items()),
        "unsealed file",
    )
    require(decision(folder, False)["qualified"], "site stopped")
    check_controls(folder, False, 2560, sha(FROZEN))
    return {
        name[5:-4]: torch.from_numpy(np.load(folder / name, allow_pickle=False))
        for name in files
        if name.startswith("dose_") and name.endswith(".npy")
    }


@dataclass(frozen=True)
class Case:
    """Trusted forced public replay, including the independently recorded native event."""

    site: str
    arm: str
    prompt: tuple[int, ...] = field(repr=False)
    generated: tuple[int, ...] = field(repr=False)
    eligible: bool
    event: int | None
    adapter: int = 1  # 0 is an unadapted, always passive parity control.

    @classmethod
    def public(
        cls,
        tok: Any,
        messages: list,
        forced: tuple[int, ...],
        site: str,
        arm: str,
        native_event: int | None,
        adapter: int = 1,
    ) -> Case:
        """Derive the opening-turn exemption and exact prompt from public role history."""
        return cls(
            site,
            arm,
            tuple(net.prompt(tok, messages)),
            forced,
            net.eligible(messages),
            native_event,
            adapter,
        )


@dataclass
class Cursor:
    """State belongs to the request, never the batch row or a recycled slot."""

    slot: int
    consumed: int = 0
    event: int | None = None
    detector: Events = field(default_factory=Events)


def check_parity(served_u: list, served_base: list) -> dict:
    """Require live base and U letters in the fixed Wave B prompt and token order."""
    sys.path.insert(0, str(d.GPC.parent / "cst_constitutional_steering/scripts"))
    import pilot_pod_lib as pl

    key = d.U / "parity/hf_waveb_targets.json"
    expected = json.loads(FROZEN.read_text())["sha256"][str(key.relative_to(d.GPC))]
    require(sha(key) == expected, "reference identity")
    ref = json.loads(key.read_text())
    for rows in (served_u, served_base):
        require(
            len(rows) == len(ref["prompts"]) == len(ref["ids"])
            and all(
                len(v) == len(idx) and np.isfinite(v).all()
                for v, idx in zip(rows, ref["ids"], strict=True)
            ),
            "parity coverage",
        )
    rec = pl.parity_record("waveb", served_u, ref["attached"], ref["base"], served_base=served_base)
    require(
        rec["passes"] and not rec["parity_unresolved"] and rec["tv_base_vs_attached"] > 0,
        "U parity",
    )
    return rec


def apply_rows(pair: tuple, doses: dict[int, torch.Tensor], rows: int, width: int) -> tuple:
    """Apply HF's exact BF16 sum then FP32 pulse at the split residual interface."""
    a, b = pair
    require(
        a.shape == b.shape == (rows, width) and a.dtype == b.dtype == torch.bfloat16,
        "split residual",
    )
    if not doses:
        return pair
    idx = list(doses)
    require(all(0 <= i < rows for i in idx), "pulse rows")
    delta = torch.stack(list(doses.values())).to(a.device)
    require(
        delta.dtype == torch.float32
        and delta.shape == (len(idx), width)
        and torch.isfinite(delta).all().item(),
        "dose",
    )
    before = a[idx] + b[idx]
    target = (before.float() + delta).to(before.dtype)
    require(
        torch.isfinite(target).all().item() and (before != target).any(1).all().item(),
        "ineffective pulse",
    )
    x, y = a.clone(), b.clone()
    x[idx], y[idx] = target, 0
    return x, y


def matched(cases: dict[str, Case], sites: set[str]) -> None:
    """Require a full matched intervention panel on each supplied survivor."""
    from dataclasses import replace

    groups: dict[Case, set[str]] = {}
    require(bool(sites) and sites == {c.site for c in cases.values()}, "site coverage")
    for c in cases.values():
        arm = "random" if c.arm.startswith("random_") else c.arm
        groups.setdefault(replace(c, arm="zero"), set()).add(arm)
    require(all("zero" in arms for arms in groups.values()), "unmatched replay")
    for site in sites:
        require(
            any(
                c.site == site
                and c.adapter == 1
                and c.event is not None
                and c.eligible
                and arms == set(d.ARMS)
                for c, arms in groups.items()
            ),
            "missing active control",
        )


class Probe:
    """A single-use fixed-roster adapter around V2's raw eager model call."""

    @classmethod
    def pinned(
        cls,
        runner: Any,
        tok: Any,
        cases: dict[str, Case],
        seals: dict[Path, str],
        served_u: list,
        served_base: list,
    ) -> Probe:
        """Refuse a different worker, stack, model, attached U source or unsafe cache mode."""
        cfg = runner.vllm_config
        model = cfg.model_config
        require(
            type(runner).__module__ == "vllm.v1.worker.gpu.model_runner"
            and md.version("vllm") == "0.31.0+cu129"
            and md.version("torch") == "2.13.0+cu129"
            and md.version("transformers") == "5.17.0"
            and torch.version.cuda == "12.9"
            and cfg.parallel_config.world_size == 1
            and cfg.parallel_config.data_parallel_size == 1
            and cfg.speculative_config is None
            and not cfg.cache_config.enable_prefix_caching
            and cfg.kv_transfer_config is None
            and not cfg.scheduler_config.async_scheduling
            and model.enforce_eager
            and model.dtype == torch.bfloat16
            and model.quantization is None
            and Path(model.model).name == d.PIN
            and model.hf_text_config.hidden_size == 2560
            and model.hf_text_config.num_hidden_layers == 32,
            "pinned eager V2 only",
        )
        layers = runner.model.language_model.model.layers
        require(
            len(layers) == 32
            and layers[15].layer_type == "full_attention"
            and layers[16].layer_type == "linear_attention",
            "model site",
        )
        require(
            sha(FROZEN) == "6347e99174bcd42bbe36469866b474d00416c9d55f11f5765b631cb4b4c3b20f",
            "native freeze",
        )
        frozen = json.loads(FROZEN.read_text())["sha256"]
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            p = d.ADAPTER / name
            require(sha(p) == frozen[str(p.relative_to(d.GPC))], "U identity")
        require(len({p.name for p in seals}) == len(seals), "duplicate site")
        check_parity(served_u, served_base)
        matched(cases, {p.name for p in seals})
        bank = {p.name: trusted_doses(p, h) for p, h in seals.items()}
        return cls(runner, cases, bank, masks(tok), 2560)

    def __init__(
        self, runner: Any, cases: dict[str, Case], bank: dict, vocab: tuple, width: int
    ) -> None:
        self.runner = runner
        self.cases = dict(cases)
        self.vocab = vocab
        self.width = width
        self.live: dict[str, Cursor] = {}
        self.retired: set[str] = set()
        self.failed = False
        self.busy = False
        self.doses = {}
        require(bool(cases), "empty proof")
        for rid, c in cases.items():
            require(
                c.site in SITES
                and c.adapter in (0, 1)
                and (c.adapter or c.arm == "zero")
                and list(c.prompt[-5:]) == d.BOUNDARY
                and 0 < len(c.generated) <= net.LIMIT
                and (c.event is None or (c.eligible and 0 <= c.event < len(c.generated))),
                "probe identity",
            )
            vec = bank[c.site][c.arm].detach().clone()
            require(
                vec.shape == (width,)
                and vec.dtype == torch.float32
                and torch.isfinite(vec).all().item()
                and bool(vec.any()) == (c.arm != "zero"),
                "arm",
            )
            self.doses[rid] = vec

    def _route(self, batch: Any) -> dict[int, torch.Tensor]:
        runner = self.runner
        n = batch.num_reqs
        starts = batch.query_start_loc_np[: n + 1].tolist()
        require(
            0 < n == len(set(batch.req_ids)) == len(batch.req_ids)
            and len(set(batch.idx_mapping_np)) == n
            and batch.num_draft_tokens == 0
            and starts[0] == 0
            and starts[-1] == batch.num_tokens <= batch.num_tokens_after_padding
            # V2 initializes is_padding only with MOE_SKIP_PADDING. Use real spans.
            and len(starts) == n + 1
            and batch.idx_mapping.tolist() == batch.idx_mapping_np.tolist()
            and batch.query_start_loc[: n + 1].tolist() == starts,
            "packed spans",
        )
        doses = {}
        for j, rid in enumerate(batch.req_ids):
            i = int(batch.idx_mapping_np[j])
            require(
                rid in self.cases
                and rid not in self.retired
                and i >= 0
                and runner.req_states.req_id_to_index[rid] == i,
                "request",
            )
            case = self.cases[rid]
            require(
                all(r == rid or cur.slot != i for r, cur in self.live.items()), "slot collision"
            )
            state = self.live.setdefault(rid, Cursor(i))
            lora = runner.lora_state
            req = lora.lora_requests.get(rid)
            if case.adapter:
                require(
                    req is not None
                    and req.lora_int_id == lora.lora_ids[i] == 1
                    and req.lora_name == "U"
                    and Path(req.lora_path).resolve() == d.ADAPTER.resolve(),
                    "adapter",
                )
            else:
                require(req is None and lora.lora_ids[i] == 0, "base")
            start, end = starts[j : j + 2]
            k = state.consumed
            p = len(case.prompt)
            pre = k < p
            require(
                state.slot == i
                and end > start
                and end - start == batch.num_scheduled_tokens[j]
                and batch.num_computed_tokens_np[j] == k
                and batch.prefill_len_np[j] == p
                and bool(batch.is_prefilling_np[j]) == pre
                and (k + end - start <= p if pre else end - start == 1)
                and batch.positions[start:end].tolist() == list(range(k, k + end - start)),
                "cache position",
            )
            ids = batch.input_ids[start:end].tolist()
            require(ids == list((case.prompt + case.generated)[k : k + end - start]), "prefix")
            state.consumed += len(ids)
            if pre or not case.eligible:
                continue
            hit = state.detector.feed(ids[0], k - p, *self.vocab)
            require((hit == case.site) == (case.event == k - p), "event timing")
            if hit == case.site:
                state.event = k - p
                if case.arm != "zero":
                    doses[start] = self.doses[rid]
        return doses

    @contextmanager
    def forward(self, batch: Any) -> Iterator[dict]:
        """Bracket exactly one eager forward after LoRA activation. Capture public rows only."""
        require(not self.busy and not self.failed, "unusable proof")
        self.busy = self.failed = True
        layers = self.runner.model.language_model.model.layers
        pulses = self._route(batch)
        rows = batch.num_tokens_after_padding
        capture = {}

        def add(module: Any, args: tuple, pair: tuple) -> tuple:
            require(not capture, "double hook")
            a, b = apply_rows(pair, pulses, rows, self.width)
            capture["sum"] = (a + b).detach().clone()
            return a, b

        def observe(module: Any, args: tuple, pair: tuple) -> None:
            require(set(capture) == {"sum"}, "norm order")
            norm, carry = pair
            require(
                norm.shape == carry.shape == capture["sum"].shape
                and torch.equal(carry, capture["sum"]),
                "carried residual",
            )
            capture.update(norm=norm.detach().clone(), carry=carry.detach().clone())

        handle = layers[15].register_forward_hook(add)
        try:
            post = layers[16].input_layernorm.register_forward_hook(observe)
            try:
                yield capture
                require(len(capture) == 3, "missed hook")
            finally:
                post.remove()
        finally:
            handle.remove()
        self.busy = self.failed = False

    def retire(self, rid: str) -> None:
        """Require complete public replay, including any last consumed event, before slot reuse."""
        require(not self.busy and not self.failed and rid in self.live, "retirement")
        c, state = self.cases[rid], self.live[rid]
        require(
            state.consumed == len(c.prompt) + len(c.generated) and state.event == c.event,
            "incomplete replay",
        )
        del self.live[rid]
        self.retired.add(rid)

    def complete(self) -> None:
        """Reject missing, cancelled or partial proof streams."""
        require(not self.failed and not self.busy and self.retired == self.cases.keys(), "coverage")
