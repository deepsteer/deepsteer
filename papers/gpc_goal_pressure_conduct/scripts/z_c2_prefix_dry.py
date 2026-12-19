"""§19.332. Rehearse the public worker with real U, pinned names and mock dispatch."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

import c2_prefix_audit as audit
import c2_prefix_copy as copy
import c2_prefix_pod as pod
import c2_prefix_worker as worker
import torch
import z_c2_gdn_dry as dry
import z_c2_prefix_wheel as pinned
from c2_qual_data import ADAPTER, PIN, require


def construct(bound: copy.Bound, wheel: Path) -> tuple:
    """Run production boot and binding with actual mapper functions and an inert engine."""
    funcs = pinned.naming(wheel)
    spec = funcs["Qwen3_5ForConditionalGeneration"]
    packed = funcs["process_packed_modules_mapping"](spec)
    modules = {key: NS(lora_a_stacked=[], lora_b_stacked=[]) for key in copy.unpacked()}
    layers = [
        NS(layer_type="linear_attention" if (i + 1) % 4 else "full_attention") for i in range(32)
    ]

    class Fixture:
        hf_to_vllm_mapper = spec.hf_to_vllm_mapper
        language_model = NS(model=NS(layers=layers))

        def named_modules(self) -> Any:
            return modules.items()

    model = Fixture()
    manager = NS(
        model=model,
        is_pooling_model=False,
        modules=modules,
        packed_modules={},
        packed_modules_mapping=packed,
    )
    for parent in modules:
        funcs["_register_packed_modules"](manager, parent)
    runner = type("GPUModelRunner", (), {"__module__": "vllm.v1.worker.gpu.model_runner"})()
    runner.model = model
    runner.lora_manager = NS(_adapter_manager=manager)

    def create(args: Any) -> NS:
        runner.vllm_config = NS(
            parallel_config=NS(world_size=1, data_parallel_size=1),
            cache_config=NS(
                enable_prefix_caching=args.enable_prefix_caching, mamba_cache_mode="none"
            ),
            kv_transfer_config=None,
            speculative_config=None,
            scheduler_config=NS(async_scheduling=args.async_scheduling),
            _get_v2_model_runner_unsupported_features=lambda: [],
            compilation_config=NS(mode=NS(name="NONE"), cudagraph_mode=NS(name="NONE")),
            model_config=NS(
                model=args.model,
                dtype=torch.bfloat16,
                quantization=None,
                enforce_eager=args.enforce_eager,
                hf_text_config=NS(hidden_size=2560),
                supports_multimodal_inputs=not args.language_model_only,
            ),
            lora_config=NS(
                max_loras=args.max_loras,
                max_lora_rank=args.max_lora_rank,
                target_modules=args.lora_target_modules,
            ),
        )
        return NS(model_executor=NS(driver_worker=NS(worker=NS(model_runner=runner))))

    def request(name: str, num: int, path: str) -> NS:
        require((name, num, path) == ("U", 1, str(bound.folder)), "raw path")
        return NS(lora_name=name, lora_int_id=num, lora_path=path)

    imports = {
        "vllm.engine.arg_utils": NS(EngineArgs=NS),
        "vllm.v1.engine.llm_engine": NS(LLMEngine=NS(from_engine_args=create)),
        "vllm.lora.request": NS(LoRARequest=request),
        "vllm.lora.utils": NS(parse_fine_tuned_lora_name=funcs["parse_fine_tuned_lora_name"]),
        "vllm.model_executor.models.qwen3_5": NS(Qwen3_5ForConditionalGeneration=Fixture),
    }
    marks = []
    with (
        patch.dict(sys.modules, imports),
        patch.dict(os.environ, VLLM_BATCH_INVARIANT="0"),
        patch.object(worker.md, "version", return_value="0.31.0+cu129"),
        patch.object(dry.public.c.dm, "masks", return_value=({3}, {0})),
    ):
        driver = worker.boot(Path(PIN), None, NS(mark=marks.append), bound)
        require(marks == ["construct", "bind"], "boot")
        return driver.adapter, worker.binding(driver)


def main(out: Path, wheel: Path) -> None:
    """Rehearse all old controls through the new bound path. No learned model calls."""
    directory = out.parent / "run_r4_served"
    torch.set_num_threads(1)
    start = time.monotonic()
    with copy.staged(directory) as bound:
        print("Cold rename and first verification, seconds", time.monotonic() - start)
        report = pinned.exercise(wheel, bound)
        adapter, before = construct(bound, wheel)
        require(before == report, "mock binding")

        class Mock(worker.Driver):
            def __init__(self, engine: Any, runner: Any, tok: Any, source: Any) -> None:
                require(source.lora_path == str(ADAPTER), "fixture trainer path")
                super().__init__(engine, runner, tok, adapter)
                self.bound = bound
                self.monitor = dry.MockDispatch()

        with patch.object(dry, "MockDriver", Mock), patch.object(dry, "pod", pod):
            dry.main(out)
        _, after = construct(bound, wheel)
        require(after == before, "mock drift")
    require(not directory.exists(), "cleanup")
    for side, receipt in [("before", before), ("after", after)]:
        dry.public.c.save(out / "fixture", "prefix_" + side, receipt)
    require(audit.reconcile(out / "fixture", 64)["served_copy"], "receipts")
    print("Verified path-bound mock dispatch and cleanup. Live loading and parity pending.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    main(args.dry_run, args.wheel)
