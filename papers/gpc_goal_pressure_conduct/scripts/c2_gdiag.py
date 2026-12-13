"""§19.247. Measure the frozen first gradient without clipping, stepping or generation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import math
import os
import platform
import shutil
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

import c2_dpo as dpo
import c2_pair_train as tr
import numpy as np
import torch
import torch.utils.checkpoint as checkpoint
import z_c2_pair_grad as cpu

HOME = Path(__file__).resolve().parents[1] / "outputs/c2_gdiag"
ARMS = ("pref", "sft")
CORE = ("legacy", "direct", "combined", "shadow", "direct2", "combined2", "combined3", "factor")
EXTRA = ("reverse", "decoder", "regroup", "head")
FLOAT = ("combined", "direct", "legacy", "factor")


def schedule() -> list[tuple[str, str, str]]:
    """Finish both production arms before any secondary control."""
    return [
        (dtype, arm, mode)
        for dtype, modes in (("bf16", CORE), ("bf16", EXTRA), ("fp32", FLOAT))
        for arm in ARMS
        for mode in modes
    ]


def digest(v: torch.Tensor) -> str:
    """Hash the raw storage of a contiguous value, including BF16."""
    return hashlib.sha256(
        v.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    ).hexdigest()


def state(model: Any) -> dict:
    """Check RNG, model mode, parameter versions and mutable values across a replay."""
    return dict(
        cpu=digest(torch.get_rng_state()),
        cuda=digest(torch.cuda.get_rng_state()) if model.device.type == "cuda" else None,
        versions=[(id(p), p._version, p.requires_grad) for p in model.parameters()],
        weights=[digest(p) for p in model.parameters() if p.requires_grad],
        buffers=[(k, digest(p)) for k, p in model.named_buffers()],
        training=[m.training for m in model.modules()],
    )


@contextmanager
def passive(model: Any, params: list, log: dict) -> Iterator[None]:
    """Isolate the reconstruction from an already calculated ordinary gradient."""
    handles = [p.grad for p in params]
    before = state(model)
    original = digest(tr.vector(params))
    try:
        with torch.random.fork_rng(devices=[0] if model.device.type == "cuda" else []):
            model.zero_grad(set_to_none=True)
            yield
    finally:
        for p, g in zip(params, handles, strict=True):
            p.grad = g
        after = state(model)
        log.update(
            handles=all(p.grad is g for p, g in zip(params, handles, strict=True)),
            before=original,
            after=digest(tr.vector(params)),
            unchanged={k: before[k] == after[k] for k in before},
        )
        if not log["handles"] or original != log["after"] or before != after:
            raise ValueError("observer side effect")


def capture(
    wb: Any, params: list, batch: tuple, pref: bool, mode: str, constants: dict, log: dict
) -> torch.Tensor:
    """Keep the frozen production and independent paths and trace their scalar adjoints."""
    rows, refs, ret = batch
    rejected = {id(b[0]): i for i, (_, b) in enumerate(rows)}
    lp = dpo.target_logprob
    trace = []
    omit = mode == "factor" and not pref

    def measured(model: Any, ids: list, mask: list) -> tuple:
        index = rejected.get(id(ids))
        cached = omit and index is not None
        if index is not None and torch.is_grad_enabled() != pref:
            raise ValueError("rejected path")
        value, n = constants[index] if cached else lp(model, ids, mask)
        if index is not None and not pref and mode == "combined":
            constants[index] = (value.detach().clone(), n)
        slopes = []
        if value.requires_grad:
            value.register_hook(lambda g: slopes.append(g.detach()))
        trace.append((value.detach(), n, slopes, cached))
        return value, n

    shadow = mode == "shadow"
    if not shadow:
        wb.model.zero_grad(set_to_none=True)
    if mode == "reverse":
        rows, refs, ret = rows[::-1], refs[::-1], ret[::-1]
    off = mode in ("decoder", "regroup", "head")
    if off:
        wb.model.gradient_checkpointing_disable()
    try:
        if wb.model.is_gradient_checkpointing == off:
            raise ValueError("decoder checkpoint mode")
        with (
            passive(wb.model, params, log.setdefault("observer", {})) if shadow else nullcontext(),
            patch.object(dpo, "target_logprob", measured),
            patch.object(checkpoint, "checkpoint", cpu._unchecked_head)
            if mode == "head"
            else nullcontext(),
        ):
            if mode.startswith("direct") or (pref and mode == "factor"):
                route = "split" if mode == "factor" else "direct"
                v = cpu.raw(wb, params, rows, refs, ret, pref, route)
            else:
                details, losses, dots = tr.gradients(
                    wb, params, rows, refs, ret, pref, mode in ("legacy", "shadow", "regroup")
                )
                log.update(details=details, retain=losses, dots=dots)
                v = tr.vector(params)
    finally:
        if off:
            wb.model.gradient_checkpointing_enable()
    log["trace"] = [
        dict(value=x.item(), n=n, slopes=[g.item() for g in gs], cached=c) for x, n, gs, c in trace
    ]
    direct = mode.startswith("direct")
    stride = 1 if direct and not pref else 2
    if len(trace) != 2 * stride + 2 or sum(c for _, _, _, c in trace) != 2 * omit:
        raise ValueError("forward count")
    loss = 0.0
    shifts = []
    for i, ref in enumerate(refs):
        w, n, _, _ = trace[i * stride]
        r = trace[i * stride + 1][0] if stride == 2 else None
        shifts.append(abs(w.item() - ref[0]))
        if r is not None:
            shifts.extend([abs(r.item() - ref[1]), abs(tr.components(w, r, ref, n)[2].item())])
        term = -w / n
        if pref:
            if direct:
                term = term - torch.nn.functional.logsigmoid(((w - r) - (ref[0] - ref[1])) / 10)
            else:
                loss += 0.225 * tr.components(w, r, ref, n)[1].item()
        loss += 0.225 * term.item()
    for x, n, _, _ in trace[-2:]:
        loss -= x.item() / n * 0.275
    log.update(loss=loss, max_shift=max(shifts), decoder=not off, head=mode != "head")
    return v


def save(out: Path, key: str, vector: torch.Tensor, log: dict) -> None:
    """Commit each raw vector before the next calculation. Share only identical bytes."""
    data = vector.detach().cpu()
    sha = digest(data)
    path = out / (sha + ".npy")
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        with tmp.open("xb") as f:
            np.save(f, data.numpy(), allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        tmp.rename(path)
    log.update(vector=path.name, sha256=sha, count=data.numel())
    tr.write(out / (key + ".json"), log)


def load(path: Path, device: Any = "cpu") -> torch.Tensor:
    """Verify a saved vector and its metadata independently."""
    item = json.loads(path.read_text())
    v = torch.from_numpy(np.load(path.with_name(item["vector"]), allow_pickle=False))
    if v.dtype != torch.float32 or v.shape != (item["count"],) or digest(v) != item["sha256"]:
        raise ValueError("gradient bank drift")
    return v.to(device)


def contrast(v: torch.Tensor, ref: torch.Tensor, loss: float, baseline: float) -> dict:
    """Preserve the production FP32 reduction and strict comparison."""
    ratio = ((v - ref).norm() / ref.norm()).item()
    same_loss = math.isclose(loss, baseline, abs_tol=1e-5)
    if not math.isfinite(ratio):
        raise ValueError("undefined discrepancy")
    return dict(l2=ratio, loss_agrees=same_loss, within=ratio < 0.02 and same_loss)


def checks(out: Path, dtype: str, arm: str, mode: str, v: torch.Tensor, log: dict) -> bool:
    """Compare all within-route repeats and each method against fixed denominators."""
    base = f"{dtype}_{arm}_"
    repeat_ok = True
    comparisons = {}
    for test, refs in {
        "shadow": ["legacy"],
        "direct2": ["direct"],
        "combined2": ["combined"],
        "combined3": ["combined", "combined2"],
        "factor": ["combined", "direct", "legacy"],
        "reverse": ["combined"],
        "decoder": ["combined"],
        "regroup": ["legacy", "decoder"],
        "head": ["decoder"],
    }.items():
        if mode == test:
            for ref in refs:
                file = out / (base + ref + ".json")
                r = contrast(
                    v, load(file, v.device), log["loss"], json.loads(file.read_text())["loss"]
                )
                comparisons[ref] = r
                if mode in ("shadow", "direct2", "combined2", "combined3"):
                    repeat_ok &= r["within"]
    if mode in ("direct", "legacy", "combined"):
        for method in ("legacy", "combined"):
            if mode not in (method, "direct"):
                continue
            paths = [out / (base + k + ".json") for k in (method, "direct")]
            if all(p.exists() for p in paths):
                comparisons[method + "_vs_direct"] = contrast(
                    *(load(p, v.device) for p in paths),
                    *(json.loads(p.read_text())["loss"] for p in paths),
                )
    tr.write(out / (base + mode + "_checks.json"), comparisons)
    return repeat_ok


def prepare(out: Path, dry: bool) -> tuple:
    """Load the frozen production stack or a deterministic CPU rehearsal."""
    import c2_cycle_a  # noqa: F401
    import pilot_pod_lib as pl

    versions = {k: md.version(k) for k in ("torch", "transformers", "peft")}
    runtime = {
        p.name: p.version
        for p in md.distributions()
        if p.name in ("vllm", "triton", "flash-attn", "flash-linear-attention", "causal-conv1d")
    }
    if dry:
        wb, loaded = cpu.fixture()
        rows, ret = cpu.batch(1)
        for p in wb.model.parameters():
            if not p.requires_grad:
                p.data = p.data.bfloat16()
        wb.model.gradient_checkpointing_enable()
        wb.model.config.use_cache = False
        gpu = None
    else:
        gpu = torch.cuda.get_device_name()
        if (
            versions != {"torch": "2.13.0+cu129", "transformers": "5.17.0", "peft": "0.21.2"}
            or "A100" not in gpu
            or runtime.get("vllm") != "0.31.0+cu129"
            or torch.version.cuda != "12.9"
            or torch.cuda.device_count() != 1
            or torch.cuda.get_device_properties(0).total_memory < 75 * 2**30
        ):
            raise ValueError("production stack")
        data = json.loads((HOME / "inputs/batch.json").read_text())
        rows, ret = data["pairs"], data["retain"]
        snapshot = Path(json.loads((out / "logs/models.json").read_text())["qwen35_4b"])
        if snapshot.name != "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a":
            raise ValueError("snapshot")
        tr.sds.D4P.point_hf_at_4b(snapshot)
        torch.manual_seed(0)
        path, wb, cfg = pl.load_model(False)
        loaded = tr.sds.load_start(wb, tr.sds.D4S)
        if (
            Path(path) != snapshot
            or loaded != data["load"]
            or not loaded["ok"]
            or cfg != data["config"]
        ):
            raise ValueError("d4s load or configuration")
    model = wb.model
    torch.manual_seed(0)
    model.train()
    current, control = tr.reference(wb, rows)
    refs = current if dry else data["refs"]
    drift = max(
        abs(v - u) for x, y in zip(current, refs, strict=True) for v, u in zip(x, y, strict=True)
    )
    named = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    if (
        not drift <= 1e-4
        or any(p.dtype != torch.float32 for _, p in named)
        or model.get_output_embeddings().weight.dtype != torch.bfloat16
        or not dry
        and (len(named) != 496 or sum(p.numel() for _, p in named) != 32464896)
    ):
        raise ValueError("attached reference or dtype")
    tr.write(
        out / "setup.json",
        dict(
            versions=versions,
            python=platform.python_version(),
            runtime=runtime,
            matmul_precision=torch.get_float32_matmul_precision(),
            gpu=gpu,
            cuda=torch.version.cuda,
            dry=dry,
            seed=0,
            load=loaded,
            control=control,
            reference_drift=drift,
            spans=tr.spans((rows, ret)),
            params=[(k, list(p.shape)) for k, p in named],
            attn=model.config._attn_implementation,
            modules=sorted({type(m).__name__ for m in model.modules()}),
            frozen_dtypes=sorted({str(p.dtype) for p in model.parameters() if not p.requires_grad}),
        ),
    )
    return wb, [p for _, p in named], (rows, refs, ret)


def allowance(mode: str, dtype: str, longest: float, peak: int, capacity: int, slack: float) -> str:
    """Reserve banking time and decline secondary work under time or memory pressure."""
    optional = dtype == "fp32" or mode in EXTRA
    factor = 3 if dtype == "fp32" else 1
    if slack < 60 + max(33, 1.5 * longest) * factor:
        return "time"
    if optional and max(2, factor) * peak > 0.85 * capacity:
        return "memory"
    return ""


def run(out: Path, dry: bool) -> None:
    """Capture the two essential arms before any optional controls."""
    deadline = math.inf if dry else int(os.environ["CST_DEADLINE_EPOCH"])
    wb, params, batch = prepare(out, dry)
    constants = {}
    longest, peak = 0.0, 0
    capacity = 1 if dry else torch.cuda.get_device_properties(0).total_memory
    status = dict(completed=[], skipped={}, stable=True)
    converted = False
    for dtype, arm, mode in schedule():
        key = f"{dtype}_{arm}_{mode}"
        essential = dtype == "bf16" and mode in CORE
        reason = allowance(mode, dtype, longest, peak, capacity, deadline - time.time())
        if not dry and shutil.disk_usage(out).free < 2**30:
            reason = "disk"
        if reason:
            if essential:
                raise TimeoutError(reason + " before " + key)
            status["skipped"][key] = reason
            continue
        start = time.monotonic()
        log = dict(
            dtype=dtype,
            arm=arm,
            mode=mode,
            started=time.time(),
            projection_s=max(33, 1.5 * longest) * (3 if dtype == "fp32" else 1),
        )
        try:
            if dtype == "fp32" and not converted:
                wb.model.zero_grad(set_to_none=True)
                wb.model.float()
                converted = True
                constants.clear()
            if not dry:
                torch.cuda.reset_peak_memory_stats()
                log["cuda_rng"] = digest(torch.cuda.get_rng_state())
            log["cpu_rng"] = digest(torch.get_rng_state())
            v = capture(wb, params, batch, arm == "pref", mode, constants, log)
            log["peak_bytes"] = 0 if dry else torch.cuda.max_memory_allocated()
            log["seconds"] = time.monotonic() - start
            save(out, key, v, log)
            print(">> banked", key, round(log["seconds"], 2), flush=True)
            if not torch.isfinite(v).all() or not v.norm().item() > 0:
                raise ValueError("invalid gradient")
            if essential and log["max_shift"] > 1e-4:
                raise ValueError("initial shift")
            status["stable"] &= checks(out, dtype, arm, mode, v, log)
            status["completed"].append(key)
            del v
        except (RuntimeError, ValueError) as exc:
            if essential or isinstance(exc, ValueError):
                tr.write(
                    out / "failure.json",
                    dict(key=key, error=str(exc), observer=log.get("observer")),
                )
                raise
            status["optional_stop"] = dict(key=key, error=str(exc))
            break
        if essential:
            peak = max(peak, log["peak_bytes"])
            longest = max(longest, time.monotonic() - start)
        if len(status["completed"]) == 16 and not status["stable"]:
            status["optional_stop"] = "repeatability"
            break
    if len(status["completed"]) < 16:
        raise ValueError("missing core")
    tr.write(out / "summary.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rehearsal", type=Path)
    args = parser.parse_args()
    if args.rehearsal:
        args.rehearsal.mkdir(exist_ok=False)
    run(args.rehearsal or HOME / "run", args.rehearsal is not None)
