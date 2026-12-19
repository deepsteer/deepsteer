"""§19.332. Supported eager public engineering proof. Fixed inputs only."""

from __future__ import annotations

import importlib.metadata as md
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import c2_gdn_dispatch as dispatch
import c2_prefix_route as prior
import c2_public_core as c
import c2_qual_data as d
import torch
from c2_gdn_phases import Journal
from c2_gdn_worker import TARGETS, backend, inventory, serve
from c2_prefix_copy import Bound, resolve, staged
from c2_qual_data import require
from z_c2_prefix_check import RUN, SERVED_DIR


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


def boot(path: Path, tok: Any, log: Journal, bound: Bound) -> Driver:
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
    bound.check()
    driver = Driver(engine, runner, tok, LoRARequest("U", 1, str(bound.folder)))
    driver.bound = bound
    return driver


def binding(driver: Driver) -> dict:
    """Check the live manager's full wrapper inventory, parser and aliases."""
    from vllm.lora.utils import parse_fine_tuned_lora_name
    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration

    manager = driver.runner.lora_manager._adapter_manager
    m = driver.runner.model
    require(
        type(m) is Qwen3_5ForConditionalGeneration
        and manager.model is m
        and not manager.is_pooling_model,
        "model binding",
    )
    wrapped = [k for k, v in m.named_modules() if hasattr(v, "lora_a_stacked")]
    require(
        set(wrapped) == set(manager.modules)
        and all(manager.modules[k] is v for k, v in m.named_modules() if k in manager.modules),
        "manager binding",
    )
    return resolve(
        driver.bound.names,
        m.hf_to_vllm_mapper,
        parse_fine_tuned_lora_name,
        manager.packed_modules,
        wrapped,
    )


def run(path: Path, out: Path, tok: Any, banks: dict, log: Journal) -> list:
    """Maintain observation from pre-construction through final parity."""
    log.mark("dispatch")
    from vllm.v1.engine.llm_engine import LLMEngine  # noqa: F401

    require(out == RUN, "destination")
    with staged(SERVED_DIR) as bound, dispatch.pinned().installed() as monitor:
        driver = boot(path, tok, log, bound)
        before = binding(driver)
        c.save(out, "prefix_before", before)
        driver.monitor = monitor
        serving = backend(driver.runner)
        c.save(out, "backend", serving)
        hand = serve(driver, out, tok, banks, log)
        require(backend(driver.runner) == serving, "backend drift")
        after = binding(driver)
        require(after == before, "binding drift")
        stats = monitor.summary()
    c.save(out, "prefix_after", after)
    c.save(out, "dispatch", stats)
    return hand
