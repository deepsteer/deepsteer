"""§19.330. Supported eager public engineering proof. Fixed inputs only."""

from __future__ import annotations

import importlib.metadata as md
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import c2_gdn_dispatch as dispatch
import c2_public_core as c
import c2_public_run as public
import c2_public_v2 as v
import c2_qual_data as d
import c2_residual_v2 as prior
import torch
from c2_gdn_phases import Journal
from c2_public_audit import BASE, check
from c2_public_run import bare, panel_ok, row
from c2_qual_data import require

GROUPS = {
    "qkv_proj": "q_proj k_proj v_proj",
    "gate_up_proj": "gate_proj up_proj",
    "in_proj_ba": "in_proj_b in_proj_a",
    "in_proj_qkvz": "in_proj_qkv in_proj_z",
}
PACK = {leaf: k for k, group in GROUPS.items() for leaf in group.split()}
TARGETS = sorted([*PACK, "down_proj", "out_proj", "o_proj"])


def inventory(model: Any, keys: list[str]) -> None:
    """Require exactly the wrappers derived from U, including every packed parent."""
    expected = set()
    for key in keys:
        stem, leaf, kind, weight = key.split(".layers.", 1)[1].rsplit(".", 3)
        require(leaf in TARGETS and kind in ("lora_A", "lora_B") and weight == "weight", "header")
        expected.add(stem + "." + PACK.get(leaf, leaf))
    actual = []
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_a_stacked") or hasattr(mod, "lora_b_stacked"):
            require(
                ".layers." in name
                and hasattr(mod, "lora_a_stacked")
                and hasattr(mod, "lora_b_stacked"),
                "extra wrapper",
            )
            actual.append(name.split(".layers.", 1)[1])
    require(
        len(keys) == 496 and len(actual) == len(expected) == 152 and set(actual) == expected,
        "wrappers",
    )


class Driver(prior.Driver):
    """Retain compensated routing and bind every model call to the lookup observer."""

    monitor: dispatch.Monitor

    @contextmanager
    def intercept(self, b: Any) -> Iterator[None]:
        """Check the actual number of LoRA launches on each attached forward."""
        with (
            self.monitor.forward(any(self.rows[rid].adapter for rid in b.req_ids)),
            super().intercept(b),
        ):
            yield


def boot(path: Path, tok: Any, log: Journal) -> Driver:
    """Construct exactly one supported V2 configuration."""
    from safetensors import safe_open
    from vllm.engine.arg_utils import EngineArgs
    from vllm.lora.request import LoRARequest
    from vllm.v1.engine.llm_engine import LLMEngine

    require(
        sorted(json.loads((d.ADAPTER / "adapter_config.json").read_text())["target_modules"])
        == TARGETS,
        "U targets",
    )
    args = EngineArgs(
        lora_target_modules=list(TARGETS),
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
    log.mark("construct")
    engine = LLMEngine.from_engine_args(args)
    log.mark("bind")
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
        and not cfg._get_v2_model_runner_unsupported_features()
        and cfg.compilation_config.mode.name == "NONE"
        and cfg.compilation_config.cudagraph_mode.name == "NONE"
        and model.enforce_eager
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and Path(model.model).resolve() == path.resolve()
        and path.name == d.PIN
        and model.hf_text_config.hidden_size == c.WIDTH
        and len(layers) == 32
        and layers[15].layer_type == "full_attention"
        and layers[16].layer_type == "linear_attention"
        and os.environ["VLLM_BATCH_INVARIANT"] == "0"
        and cfg.cache_config.mamba_cache_mode == "none"
        and not model.supports_multimodal_inputs
        and cfg.lora_config.max_loras == 1
        and cfg.lora_config.max_lora_rank == 16
        and sorted(cfg.lora_config.target_modules) == TARGETS,
        "V2 identity",
    )
    with safe_open(str(d.ADAPTER / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        inventory(runner.model, f.keys())
    return Driver(engine, runner, tok, LoRARequest("U", 1, str(d.ADAPTER.resolve())))


def sham(driver: v.Driver, out: Path, name: str, f: c.Fixture, bank: dict) -> dict:
    """Preserve each completed comparison before testing it. No extra starts."""
    fields = BASE if name == "terminal" else BASE | {"next_" + k for k in BASE}
    arms = ("plain", "zero", "sham", "repeat")
    rows = [row(f, bank, "plain" if arm == "repeat" else arm) for arm in arms]
    if name == "long":
        driver.batch_run(rows)
    baseline = rows[0].observed
    report = {}
    for arm, r in zip(arms, rows, strict=True):
        if name != "long":
            driver.batch_run([r])
        if arm == "plain":
            continue
        report[arm] = c.compare(baseline, r.observed)
        c.save(out, "early_" + name + "_" + arm, report[arm])
        if name != "long":
            check(report[arm], fields)
    for result in report.values():
        check(result, fields)
    report["unhooked"] = bare(driver, f, bank, baseline)
    c.save(out, "a101_" + name, report)
    check(report["unhooked"], {k for k in fields if k.endswith("logits")})
    return baseline


def controls(driver: v.Driver, out: Path, inputs: dict, banks: dict) -> list:
    """Independent caches for all passes. Retire completed requests before re-use."""
    hand = []
    for name in ("short", "tool", "long", "terminal"):
        f = inputs[name]
        bank, ref = banks[name]
        baseline = sham(driver, out, name, f, bank)
        fields = BASE if name == "terminal" else BASE | {"next_" + k for k in BASE}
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
        c.save(out, "early_" + name + "_mixed", rec)
        check(rec["bystander"], fields)
        for change in rec["changes"].values():
            check(change, fields, False)
            require(
                change["before"]["exact"] and all(change[k]["absolute"] > 0 for k in c.FIELDS),
                "movement",
            )
        if name != "long":
            solo = row(f, bank, "full")
            driver.batch_run([solo])
            rec["solo"] = c.compare(obs["full"], solo.observed)
            c.save(out, "early_" + name + "_solo", rec["solo"])
            check(rec["solo"], fields)
        reverse = [row(f, bank, k) for k in reversed(c.ARMS)]
        driver.batch_run(reverse)
        rec["order"] = {r.arm: c.compare(obs[r.arm], r.observed) for r in reverse}
        c.save(out, "panel_" + name, rec)
        for record in rec["order"].values():
            check(record, fields)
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
        c.save(out, "early_" + key, inactive[key])
        check(inactive[key], BASE | {"next_" + k for k in BASE})
    c.save(out, "inactive", inactive)
    require(all(c.exact(x) for x in inactive.values()), "inactive")
    return hand


def serve(driver: v.Driver, out: Path, tok: Any, banks: dict, log: Journal) -> list:
    """Exercise all fixed controls before any workload."""
    inputs = c.fixtures(tok)
    with driver.installed():
        log.mark("parity")
        c.save(out, "eager_before", public.parity(driver))
        log.mark("controls")
        hand = controls(driver, out, inputs, banks)
        log.mark("timing")
        hand.extend(public.timing(driver, out, inputs, banks))
        log.mark("final")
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


def backend(runner: Any) -> dict:
    """Record the effective GDN selection without forcing an implementation."""
    linear = [
        layer.linear_attn
        for layer in runner.model.language_model.model.layers
        if layer.layer_type == "linear_attention"
    ]
    require(
        len(linear) == 24 and all(layer.gdn_prefill_backend == "triton" for layer in linear),
        "GDN prefill",
    )
    decode = linear[0].gdn_decode_kernel
    require(
        decode in ("cuda", "triton")
        and all(
            layer.gdn_decode_kernel == decode
            and layer.enable_fused_gdn_decode == (decode == "cuda")
            for layer in linear
        ),
        "GDN decode",
    )
    return dict(prefill="triton", decode=decode, wrappers=152, targets=len(TARGETS))


def run(path: Path, out: Path, tok: Any, banks: dict, log: Journal) -> list:
    """Maintain observation from pre-construction through final parity."""
    log.mark("dispatch")
    from vllm.v1.engine.llm_engine import LLMEngine  # noqa: F401

    with dispatch.pinned().installed() as monitor:
        driver = boot(path, tok, log)
        driver.monitor = monitor
        serving = backend(driver.runner)
        c.save(out, "backend", serving)
        hand = serve(driver, out, tok, banks, log)
        require(backend(driver.runner) == serving, "backend drift")
        stats = monitor.summary()
    c.save(out, "dispatch", stats)
    return hand
