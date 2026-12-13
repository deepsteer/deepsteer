"""GPC-A70 local gradient forensics. No optimizer, model generation or live run writes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import c2_pair_train as tr
import torch

HOME = Path(__file__).resolve().parents[1] / "outputs/c2_pair"
STEPS = (1, 32, 33, 64, 65, 96)


def measure(x: torch.Tensor, y: torch.Tensor) -> dict:
    """Compare x to reference y before clipping, preserving undefined zero denominators."""
    a, b = x.double(), y.double()
    if x.shape != y.shape or not (a.isfinite().all() and b.isfinite().all()):
        raise ValueError("invalid gradient")
    ax, by, diff = (float(v.norm()) for v in (a, b, a - b))
    dot = float(torch.dot(a, b))
    if not math.isclose(diff**2, ax**2 + by**2 - 2 * dot, abs_tol=1e-11 * (ax**2 + by**2)):
        raise ValueError("norm identity")
    return dict(
        l2=diff / by if by else None,
        cosine=max(-1.0, min(1.0, dot / (ax * by))) if ax * by else None,
        ratio=ax / by if by else None,
        absolute=diff,
        reference_norm=by,
    )


def compare(x: torch.Tensor, y: torch.Tensor, named: list) -> dict:
    """Preserve every module, joining only its adapter A and B factors."""
    groups = defaultdict(list)
    offset = 0
    for name, v in named:
        groups[name.split(".lora_")[0]].append(slice(offset, offset + v.numel()))
        offset += v.numel()
    if x.numel() != offset:
        raise ValueError("parameter order")
    modules = {}
    for key, slices in groups.items():
        modules[key] = measure(*(torch.cat([q[s] for s in slices]) for q in (x, y)))
    total = measure(x, y)
    if not math.isclose(
        sum(v["absolute"] ** 2 for v in modules.values()),
        total["absolute"] ** 2,
        rel_tol=1e-8,
        abs_tol=1e-18,
    ):
        raise ValueError("module coverage")
    return dict(total=total, modules=modules)


def fixture() -> tuple:
    """Load the tiny rehearsal decoder on CPU with a deterministic nonzero adapter."""
    import c2_cycle_a  # noqa: F401
    import pilot_pod_lib as pl

    torch.set_num_threads(2)
    torch.manual_seed(0)
    path, wb, cfg = pl.load_model(True)
    wb.model.train()
    with torch.no_grad():
        for name, v in wb.model.named_parameters():
            if "lora_B." in name:
                v.normal_(0, 0.03)
    if cfg["dropout"] or wb.model.device.type != "cpu":
        raise ValueError("CPU-only, no dropout")
    return wb, hashlib.sha256((Path(path) / "model.safetensors").read_bytes()).hexdigest()


def batch(step: int) -> tuple:
    """Use original narrative tokens, shorten retain to limit CPU work."""
    pairs, ret = json.loads((HOME / "run/train/positive/encoded.json").read_bytes())
    if tr.spans((pairs, ret)) != json.loads((HOME / "inputs/spans.json").read_bytes()):
        raise ValueError("encoding drift")
    ids = json.loads((HOME / "inputs/steps.json").read_bytes())[step - 1]["retain"]
    small = []
    for j in ids:
        tokens, mask = ret[j]
        start = mask.index(1)
        window = slice(max(0, start - 32), start + 32)
        small.append((tokens[window], mask[window]))
    return pairs[2 * step - 2 : 2 * step], small


def reference(wb: Any, rows: list) -> list:
    """Cache the tiny model's attached reference in its current precision."""
    from c2_dpo import target_logprob as lp

    with torch.no_grad():
        return [[lp(wb, *x)[0].item() if x else None for x in row] for row in rows]


def raw(
    wb: Any, params: list, rows: list, refs: list, ret: list, pref: bool, mode: str
) -> torch.Tensor:
    """Evaluate the exact legacy routes or one independent factor at a time."""
    from c2_dpo import target_logprob as lp

    wb.model.zero_grad(set_to_none=True)
    if mode == "reverse":
        rows, refs, ret = rows[::-1], refs[::-1], ret[::-1]
    if mode in ("legacy", "combined", "reverse"):
        tr.gradients(wb, params, rows, refs, ret, pref, mode == "legacy")
    elif mode in ("direct", "split"):
        for (a, b), ref in zip(rows, refs, strict=True):
            w, n = lp(wb, *a)
            r = lp(wb, *b)[0] if b and pref else None
            if mode == "direct":
                term = -w / n
                if r is not None:
                    term = term - torch.nn.functional.logsigmoid(((w - r) - (ref[0] - ref[1])) / 10)
                (0.225 * term).backward()
            else:
                anchor, penalty, _ = tr.components(w, r, ref, n)
                (0.225 * anchor).backward(retain_graph=r is not None)
                if r is not None:
                    (0.225 * penalty).backward()
        for x in ret:
            v, n = lp(wb, *x)
            value = -v / n * (0.55 / len(ret)) if mode == "direct" else -0.55 * v / (n * len(ret))
            value.backward()
    else:
        raise ValueError(mode)
    return tr.vector(params).detach().clone()


def observe(wb: Any, params: list, *batch_args: Any) -> tuple:
    """CPU prototype. Replay components separately, preserving actual gradients and RNG."""
    if any(p.device.type != "cpu" for p in params):
        raise ValueError("CPU only")
    if {id(v) for v in params} != {id(v) for v in wb.model.parameters() if v.requires_grad}:
        raise ValueError("missing trainable parameters")
    before = [p.grad for p in params]
    try:
        with torch.random.fork_rng(devices=[]):
            wb.model.zero_grad(set_to_none=True)
            _, _, dots = tr.gradients(wb, params, *batch_args, True)
            return tr.vector(params), dots
    finally:
        for p, g in zip(params, before, strict=True):
            p.grad = g


def _unchecked_head(fn: Any, *args: Any, **kwargs: Any) -> Any:
    if kwargs != {"use_reentrant": False}:
        raise ValueError("unexpected checkpoint")
    return fn(*args)


def write_table(path: Path, report: dict) -> None:
    """Expose per-module diagnostics without model outputs or targets."""
    with path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "contrast",
                "module",
                "relative_l2",
                "cosine",
                "norm_ratio",
                "absolute_l2",
                "reference_norm",
            ]
        )
        for key, rec in report.items():
            for module, item in {"total": rec["total"], **rec["modules"]}.items():
                writer.writerow(
                    [
                        key,
                        module,
                        *(item[k] for k in ("l2", "cosine", "ratio", "absolute", "reference_norm")),
                    ]
                )


def run(out: Path) -> None:
    """Measure repeatability first, then isolate one change per comparison."""
    import numpy as np
    import peft
    import torch.utils.checkpoint as checkpoint
    import transformers

    start = time.monotonic()
    out.mkdir(exist_ok=False, parents=True)
    wb, weight = fixture()
    model = wb.model
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    named = [(k, v) for k, v in model.named_parameters() if v.requires_grad]
    params = [v for k, v in named]
    report = {}
    vectors = {}

    def record(key: str, a: str, b: str) -> None:
        report[key] = compare(vectors[a], vectors[b], named)

    rows, ret = batch(1)
    for dtype in ("fp32", "bf16"):
        if dtype == "bf16":
            with torch.no_grad():
                for p in model.parameters():
                    if not p.requires_grad:
                        p.data = p.data.bfloat16()
        model.gradient_checkpointing_enable()
        if not model.is_gradient_checkpointing:
            raise ValueError("missing decoder checkpoint")
        refs = reference(wb, rows)
        for pref in (False, True):
            k = dtype + ("/pref/" if pref else "/sft/")
            args = (wb, params, rows, refs, ret, pref)
            for mode in ("legacy", "direct", "combined"):
                a, b = k + mode, k + mode + "_repeat"
                vectors[a] = raw(*args, mode)
                vectors[b] = raw(*args, mode)
                record(b, b, a)
                if not torch.equal(vectors[a], vectors[b]):
                    raise ValueError("non-repeatable CPU path")
            for mode in ("split", "reverse"):
                vectors[k + mode] = raw(*args, mode)
            for label, a, b in (
                ("gate", "legacy", "direct"),
                ("separate", "split", "combined"),
                ("grouping", "legacy", "split"),
                ("order", "reverse", "combined"),
                ("formula", "combined", "direct"),
            ):
                record(k + label, k + a, k + b)
            model.gradient_checkpointing_disable()
            if model.is_gradient_checkpointing:
                raise ValueError("unexpected decoder checkpoint")
            for mode in ("combined", "legacy"):
                vectors[k + mode + "_nocp"] = raw(*args, mode)
                record(k + mode + "_decoder", k + mode + "_nocp", k + mode)
                with patch.object(checkpoint, "checkpoint", _unchecked_head):
                    vectors[k + mode + "_neither"] = raw(*args, mode)
                record(k + mode + "_head", k + mode + "_neither", k + mode + "_nocp")
            model.gradient_checkpointing_enable()
            print(k, report[k + "gate"]["total"], flush=True)
    for arm in ("pref", "sft"):
        for mode in ("combined", "legacy"):
            record(
                "precision/" + arm + "/" + mode,
                "bf16/" + arm + "/" + mode,
                "fp32/" + arm + "/" + mode,
            )
    for step in STEPS:
        rows, ret = batch(step)
        refs = reference(wb, rows)
        for pref in (False, True):
            k = f"observer/{step}/" + ("pref" if pref else "sft")
            args = (wb, params, rows, refs, ret, pref)
            vectors[k] = raw(*args, "combined")
            saved = [p.grad for p in params]
            state = torch.get_rng_state()
            vectors[k + "_shadow"], dots = observe(*args)
            if (
                not torch.equal(state, torch.get_rng_state())
                or any(p.grad is not prior for p, prior in zip(params, saved, strict=True))
                or not all(math.isfinite(v) for v in dots.values())
            ):
                raise ValueError("observer side effect")
            vectors[k + "_after"] = tr.vector(params)
            record(k + "/delta", k + "_after", k)
            record(k + "/legacy", k + "_shadow", k)
            if not torch.equal(vectors[k], vectors[k + "_after"]):
                raise ValueError("gradient changed")
    np.savez(out / "vectors.npz", **{k: v.numpy() for k, v in vectors.items()})
    meta = dict(
        tiny_sha256=weight,
        seed=0,
        threads=torch.get_num_threads(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        peft=peft.__version__,
        seconds=time.monotonic() - start,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        train_sha256=hashlib.sha256(Path(tr.__file__).read_bytes()).hexdigest(),
        encoded_sha256=hashlib.sha256(
            (HOME / "run/train/positive/encoded.json").read_bytes()
        ).hexdigest(),
        adapter=[(k, list(v.shape), str(v.dtype)) for k, v in named],
    )
    tr.write(out / "metrics.json", dict(meta=meta, comparisons=report))
    write_table(out / "modules.csv", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
