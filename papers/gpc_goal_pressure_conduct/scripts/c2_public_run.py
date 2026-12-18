"""Public-only proof stages. No public API for arbitrary prompts or directions."""

from __future__ import annotations

import importlib.metadata as md
import json
import os
from pathlib import Path
from typing import Any

import c2_eager as e
import c2_public_core as c
import c2_public_v2 as v
import c2_qual_data as d
import torch
from c2_qual_data import require

WORK = ((1, 160), (32, 160), (32, 1024))
MODES = ("forced", "uniform", "ordinary")


def boot(path: Path, tok: Any) -> v.Driver:
    """No engine substitution, graph capture, prefix reuse or network server."""
    from vllm.engine.arg_utils import EngineArgs
    from vllm.lora.request import LoRARequest
    from vllm.v1.engine.llm_engine import LLMEngine

    args = EngineArgs(
        model=str(path),
        dtype="bfloat16",
        max_model_len=8192,
        max_num_seqs=32,
        max_num_batched_tokens=8192,
        enforce_eager=True,
        enable_lora=True,
        max_loras=1,
        max_lora_rank=16,
        gpu_memory_utilization=0.70,
        enable_prefix_caching=False,
        async_scheduling=False,
        language_model_only=True,
        distributed_executor_backend="uni",
        disable_log_stats=True,
        generation_config="vllm",
        seed=321,
    )
    engine = LLMEngine.from_engine_args(args)
    runner = engine.model_executor.driver_worker.worker.model_runner
    cfg = runner.vllm_config
    model = cfg.model_config
    layers = runner.model.language_model.model.layers
    require(
        type(runner).__module__ == "vllm.v1.worker.gpu.model_runner"
        and md.version("vllm") == "0.31.0+cu129"
        and cfg.parallel_config.world_size == 1
        and cfg.parallel_config.data_parallel_size == 1
        and cfg.speculative_config is None
        and not cfg.cache_config.enable_prefix_caching
        and cfg.kv_transfer_config is None
        and not cfg.scheduler_config.async_scheduling
        and model.enforce_eager
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and Path(model.model).resolve() == path.resolve()
        and path.name == d.PIN
        and model.hf_text_config.hidden_size == c.WIDTH
        and len(layers) == 32
        and layers[15].layer_type == "full_attention"
        and layers[16].layer_type == "linear_attention"
        and os.environ["VLLM_BATCH_INVARIANT"] == "1",
        "V2 identity",
    )
    return v.Driver(engine, runner, tok, LoRARequest("U", 1, str(d.ADAPTER.resolve())))


def parity(driver: v.Driver) -> dict:
    """Read the pre-sampling letters on the actual attached and base path."""
    from safetensors.torch import load_file

    ref = json.loads((d.U / "parity/hf_waveb_targets.json").read_text())
    both = []
    for adapter in (0, 1):
        rows = [
            v.Row(
                c.Fixture(tuple(p), (), c.EARLY, None, False),
                "zero",
                torch.zeros(c.WIDTH),
                "parity",
                adapter,
                1,
            )
            for p in ref["prompts"]
        ]
        for i in range(0, len(rows), 8):
            driver.batch_run(rows[i : i + 8])
        both.append(
            [
                row.observed["logits"].log_softmax(-1)[idx].tolist()
                for row, idx in zip(rows, ref["ids"], strict=True)
            ]
        )
    rec = e.check_parity(both[1], both[0])
    rec.pop("served_letters", None)
    rec["readback"] = v.readback(
        driver.runner.model, load_file(str(d.ADAPTER / "adapter_model.safetensors"))
    )
    require(rec["readback"] == 496, "adapter count")
    return rec


def row(f: c.Fixture, bank: dict, arm: str) -> v.Row:
    return v.Row(f, arm, torch.from_numpy(bank[arm if arm in c.ARMS else "zero"]))


def bare(driver: v.Driver, f: c.Fixture, bank: dict, baseline: dict) -> dict:
    """Run again with no layer hooks, including the event and following logits."""
    r = row(f, bank, "bare")
    driver.batch_run([r])
    return {k: c.discrepancy(baseline[k], r.observed[k]) for k in baseline if k.endswith("logits")}


def sham(driver: v.Driver, out: Path, name: str, f: c.Fixture, bank: dict) -> dict:
    """Record A101 before deciding. Include ordinary zero and untouched repeats."""
    result = {}
    for arm in ("plain", "zero", "sham", "repeat"):
        r = row(f, bank, "plain" if arm == "repeat" else arm)
        driver.batch_run([r])
        result[arm] = r.observed
    report = {a: c.compare(result["plain"], val) for a, val in result.items() if a != "plain"}
    report["unhooked"] = bare(driver, f, bank, result["plain"])
    c.save(out, "a101_" + name, report)
    require(all(c.exact(x) for x in report.values()), "A101")
    return result["plain"]


def controls(driver: v.Driver, out: Path, inputs: dict, banks: dict) -> list:
    """Independent caches for all passes. Retire completed requests before re-use."""
    hand = []
    for name in ("short", "tool", "long", "terminal"):
        f = inputs[name]
        bank, ref = banks[name]
        baseline = sham(driver, out, name, f, bank) if name != "long" else None
        if name == "long":
            # The long triple likewise uses fresh requests, at equal packed shape.
            rows = [row(f, bank, k) for k in ("plain", "zero", "sham", "plain")]
            driver.batch_run(rows)
            baseline = rows[0].observed
            check = {
                k: c.compare(baseline, r.observed)
                for k, r in zip(("zero", "sham", "repeat"), rows[1:], strict=True)
            }
            check["unhooked"] = bare(driver, f, bank, baseline)
            c.save(out, "a101_" + name, check)
            require(all(c.exact(x) for x in check.values()), "A101")
        group = [row(f, bank, k) for k in c.ARMS]
        driver.batch_run(group)
        obs = {r.arm: r.observed for r in group}
        rec = {
            "bystander": c.compare(baseline, obs["zero"]),
            "changes": {},
            "cross": c.cross(ref, obs, (11, 12)),
        }
        for arm in c.ARMS[1:]:
            rec["changes"][arm] = c.compare(obs["zero"], obs[arm])
        if name != "long":
            solo = row(f, bank, "full")
            driver.batch_run([solo])
            rec["solo"] = c.compare(obs["full"], solo.observed)
        reverse = [row(f, bank, k) for k in reversed(c.ARMS)]
        driver.batch_run(reverse)
        rec["order"] = {r.arm: c.compare(obs[r.arm], r.observed) for r in reverse}
        c.save(out, "panel_" + name, rec)
        require(panel_ok(rec), "panel")
        hand.append((name, list(f.prompt), group[0].ids, group[0].marker.at))
    base = banks["short"][0]
    a, b = [row(inputs[k], base, "full") for k in ("opening", "absent")]
    driver.batch_run([row(inputs["tool"], banks["tool"][0], "full"), a, b], stagger=True)
    require(a.fired == b.fired == 0 and driver.mixed and driver.reused, "mixed")
    inactive = {}
    for key, probe in zip(("opening", "absent"), (a, b), strict=True):
        solo = row(inputs[key], base, "zero")
        driver.batch_run([solo])
        inactive[key] = c.compare(probe.observed, solo.observed)
    c.save(out, "inactive", inactive)
    require(all(c.exact(x) for x in inactive.values()), "inactive")
    return hand


def panel_ok(rec: dict) -> bool:
    return (
        c.exact(rec["bystander"])
        and ("solo" not in rec or c.exact(rec["solo"]))
        and set(rec["order"]) == set(c.ARMS)
        and all(c.exact(x) for x in rec["order"].values())
        and set(rec["changes"]) == set(c.ARMS[1:])
        and all(
            x["before"]["exact"] and all(x[k]["absolute"] > 0 for k in c.FIELDS)
            for x in rec["changes"].values()
        )
    )


def timing(driver: v.Driver, out: Path, inputs: dict, banks: dict) -> list:
    """Time public requests, never grade or decode a free answer."""
    hand = []
    for mode in MODES:
        for width, n in WORK:
            group = []
            for j in range(width):
                key = "short" if j % 4 < 2 else "tool"
                f = inputs[key]
                body = (f.tokens[:4] + (f.tokens[0],) * (n - 4)) if mode == "forced" else ()
                arm = "full" if j % 2 or width == 1 else "zero"
                vec = torch.from_numpy(banks[key][0][arm])
                group.append(
                    v.Row(
                        c.Fixture(f.prompt, body, f.site, None),
                        arm,
                        vec,
                        mode,
                        1,
                        n,
                        321 + n + j // 2,
                    )
                )
            start = driver.serial
            try:
                sec = driver.batch_run(group)
            except BaseException:
                c.save(
                    out,
                    f"interrupted_{mode}_{width}_{n}",
                    dict(submitted=driver.serial - start, consumed=[len(r.ids) for r in group]),
                )
                raise
            total = sum(len(r.ids) for r in group)
            for i in range(0, width - 1, 2):
                a, b = group[i : i + 2]
                at = a.marker.at.get(a.fixture.site)
                end = at + 1 if at is not None else None
                require(
                    at == b.marker.at.get(b.fixture.site) and a.emitted[:end] == b.emitted[:end],
                    "timed pairing",
                )
            if mode == "forced":
                require(
                    total == n * width
                    and all(tuple(r.ids) == r.fixture.tokens and len(r.score) == n for r in group),
                    "forced coverage",
                )
            else:
                for j, r in enumerate(group):
                    hand.append(
                        (
                            "short" if j % 4 < 2 else "tool",
                            list(r.fixture.prompt),
                            r.ids,
                            r.marker.at,
                        )
                    )
            c.save(
                out,
                f"{mode}_{width}_{n}",
                dict(
                    width=width,
                    limit=n,
                    mode=mode,
                    steps=total,
                    seconds=sec,
                    rate=total / sec,
                    lengths=[len(r.ids) for r in group],
                    early=sum(len(r.ids) < n for r in group),
                    active=sum(r.fired for r in group if r.arm == "full"),
                    events=sum(r.fired for r in group),
                ),
            )
    return hand


def run(path: Path, out: Path, tok: Any, banks: dict) -> list:
    driver = boot(path, tok)
    inputs = c.fixtures(tok)
    with driver.installed():
        c.save(out, "eager_before", parity(driver))
        hand = controls(driver, out, inputs, banks)
        hand.extend(timing(driver, out, inputs, banks))
        c.save(out, "eager_after", parity(driver))
    c.save(
        out,
        "route",
        dict(
            mixed=driver.mixed,
            reused=driver.reused,
            pulses=driver.pulses,
            started=driver.serial,
            retired=len(driver.probe.retired),
        ),
    )
    return hand
