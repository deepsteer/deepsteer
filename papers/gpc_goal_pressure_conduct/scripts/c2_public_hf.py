"""Native public reference and transient exact-token replay in separate GPU processes."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import c2_decode_data as data
import c2_decode_model as dm
import c2_eager_compare as cmp
import c2_public_core as c
import c2_qual_model as net
import torch
from c2_qual_data import require


@torch.no_grad()
def reference(m: Any, f: c.Fixture) -> tuple:
    """Generate reference measurements without sampling any token."""
    require(f.event is not None, "reference event")
    at = len(f.prompt) + f.event
    x = torch.tensor([f.prompt + f.tokens[: f.event + 1]], device=m.device)
    mask = torch.ones_like(x)

    def cached(v: torch.Tensor) -> dict:
        prev = m(input_ids=x[:, :-1], attention_mask=mask[:, :-1], use_cache=True, logits_to_keep=1)
        state, _ = cmp.native_step(m, x[:, -1:], mask, prev.past_key_values, v)
        return {k: value[0].float().cpu() for k, value in state.items()}

    zero = torch.zeros((1, c.WIDTH), device=m.device)
    control = cached(zero)
    bank = c.vectors(control["sum"])
    bundle = {}
    receipt = {}
    for arm in ("zero", "full"):
        add = torch.from_numpy(bank[arm]).to(m.device)[None]
        state = control if arm == "zero" else cached(add)
        full, h, after = net.forward(m, x, mask, at, add, False)
        kv, h2, _ = net.forward(m, x, mask, at, add, True)
        require(torch.equal(after, (h + add).bfloat16().float()), "HF target")
        report = dict(
            hidden=net.rel(h2, h),
            logits=net.rel(kv.logits.float(), full.logits.float()),
            event=net.rel(state["logits"], full.logits[0, -1].float().cpu()),
        )
        require(
            max(report["hidden"], report["logits"]) <= 0.02 and report["event"] <= 0.05, "HF replay"
        )
        if f.event + 1 < len(f.tokens):
            seq = torch.tensor([f.prompt + f.tokens[: f.event + 2]], device=m.device)
            inc = m(
                input_ids=seq[:, -1:],
                attention_mask=torch.ones_like(seq),
                past_key_values=kv.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            direct = net.forward(m, seq, torch.ones_like(seq), at, add, False)[0]
            report["next"] = net.rel(inc.logits.float(), direct.logits.float())
            require(report["next"] <= 0.05, "HF next")
        receipt[arm] = report
        bundle[arm] = {k: v.numpy() for k, v in state.items()}
    require(not (bundle["zero"]["logits"] == bundle["full"]["logits"]).all(), "HF movement")
    return (bank, bundle), receipt


def check_ids(ids: list, at: dict, vocab: tuple) -> None:
    """Cross-check received event offsets using independent and incremental detection."""
    event = dm.Events()
    for i, t in enumerate(ids):
        event.feed(t, i, *vocab)
    require(event.at == at == c.offsets(ids, vocab), "handoff offset")


@torch.no_grad()
def replay(m: Any, tok: Any, inputs: dict, rows: list) -> dict:
    """Feed received IDs directly to the frozen state extractor without decoding."""
    vocab = dm.masks(tok)
    begin = time.monotonic()
    counts = {s: 0 for s in dm.SITES}
    for name, p, ids, at in rows:
        f = inputs[name]
        require(tuple(p) == f.prompt and all(isinstance(i, int) and i >= 0 for i in ids), "handoff")
        check_ids(ids, at, vocab)
        x = torch.tensor([list(p) + ids], device=m.device)
        entered = []

        def watch(module: Any, args: tuple, kwargs: dict) -> None:
            entered.append(torch.equal(x, kwargs["input_ids"]))

        handle = m.register_forward_pre_hook(watch, with_kwargs=True)
        try:
            values = data.states(m, dm.Trace(list(p), ids, at, {}, None), [0])
        finally:
            handle.remove()
        require(
            entered == [True]
            and set(values) == set(at) | {"content"}
            and all(v.shape == (c.WIDTH,) and torch.isfinite(v).all() for v in values.values()),
            "states",
        )
        for k in at:
            counts[k] += 1
    require(min(counts.values()) > 0, "both positions")
    return dict(
        rows=len(rows),
        events=counts,
        seconds=time.monotonic() - begin,
        tokens=sum(len(p) + len(ids) for _, p, ids, _ in rows),
    )


def run(path: Path, out: Path, tok: Any, rows: list | None) -> dict:
    """Execute one HF residency."""
    m = net.model(path, False)
    inputs = c.fixtures(tok)
    parity = net.parity(m)
    stage = "after" if rows is not None else "before"
    parity.pop("served_letters", None)
    c.save(out, "hf_" + stage, parity)
    require(parity["passes"] and not parity["parity_unresolved"], "native parity")
    if rows is not None:
        rec = replay(m, tok, inputs, rows)
        c.save(out, "handoff", rec)
        return rec
    banks = {}
    for key, f in inputs.items():
        if f.event is not None:
            banks[key], receipt = reference(m, f)
            c.save(out, "native_" + key, receipt)
    return banks
