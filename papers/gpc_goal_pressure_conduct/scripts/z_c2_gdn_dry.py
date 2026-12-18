"""§19.330. Filtered mock control flow only. Never call a language model."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Iterator
from unittest.mock import patch

import c2_gdn_audit as audit
import c2_gdn_dispatch as dispatch
import c2_gdn_pod as pod
import c2_gdn_worker as worker
import torch
import z_c2_public_dry as public
import z_c2_release_dry as release
import z_c2_residual_verify as verify
from c2_gdn_phases import Journal, plan
from c2_qual_data import ADAPTER, PIN, require
from z_c2_residual_dry import Unrounded


def adapter() -> None:
    """Check real U via packed CPU storage and inject a surplus wrapper and bad weight."""
    read = public.v.readback
    require(
        sorted(json.loads((ADAPTER / "adapter_config.json").read_text())["target_modules"])
        == worker.TARGETS,
        "targets",
    )

    def checked(model: Any, weights: dict) -> int:
        worker.inventory(model, list(weights))
        modules = model.named_modules()
        extra = NS(
            named_modules=lambda: [*modules, ("model.layers.0.linear_attn.conv1d", modules[0][1])]
        )
        try:
            worker.inventory(extra, list(weights))
        except ValueError:
            pass
        else:
            raise AssertionError("extra wrapper")
        count = read(model, weights)
        first = modules[0][1].lora_a_stacked[0]
        first[0, 0, 0, 0] += 1
        try:
            read(model, weights)
        except ValueError as exc:
            require(str(exc) == "U A", "wrong fault")
        else:
            raise AssertionError("readback")
        return count

    with patch.object(public.v, "readback", checked):
        public.adapter()


class MockDispatch:
    """Supply counts only. Actual Python kernel dispatch is checked separately."""

    count = 0

    @contextmanager
    def forward(self, attached: bool) -> Iterator[None]:
        self.count += int(attached)
        yield


class MockDriver(worker.Driver):
    """Use the production callback around a synthetic arithmetic function."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.monitor = MockDispatch()


def mock_run(path: Path, out: Path, tok: Any, banks: dict) -> list:
    """Retain actual checks, order and journals around synthetic callbacks."""
    driver = public.live.boot(path, tok)
    for stage in audit.STAGES:
        log = Journal(out, stage)
        for phase in plan(stage):
            if phase == "parity":
                hand = worker.serve(driver, out, tok, banks, log)
                continue
            if phase not in ("controls", "timing", "final"):
                log.mark(phase)
    layer = NS(
        layer_type="linear_attention",
        linear_attn=NS(
            gdn_prefill_backend="triton", gdn_decode_kernel="cuda", enable_fused_gdn_decode=True
        ),
    )
    runner = NS(model=NS(language_model=NS(model=NS(layers=[layer] * 24))))
    public.c.save(out, "backend", worker.backend(runner))
    n = driver.monitor.count
    public.c.save(
        out,
        "dispatch",
        dict(
            lookups=n * 152,
            launches=n * 152,
            served=n * 152,
            attached=n,
            split_k=1,
            block_k=256,
            tuning=dispatch.DIGEST,
        ),
    )
    return hand


def main(out: Path) -> None:
    """No HF forward, weights initialization, network, GPU or output from an actual model."""
    from transformers import AutoTokenizer

    torch.set_num_threads(1)
    out.mkdir()
    print("Integer lattice", verify.boundaries())
    print("Doses", verify.doses())
    adapter()
    path = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots" / PIN
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    c = public.c
    inputs = c.fixtures(tok)
    vocab = c.dm.masks(tok)
    require(sum(len(inputs[k].prompt) for k in ("short", "tool")) * 16 <= 8192, "prefill")
    with (
        patch.object(public, "Norm", Unrounded),
        patch.object(public.v, "Driver", MockDriver),
        patch.object(public.live, "controls", worker.controls),
        patch.object(public.live, "run", mock_run),
    ):
        public.packed(out, inputs, vocab)
        with patch.object(c, "WIDTH", 64), patch.object(c.net, "CLOSE", 4):
            public.accounting(out / "fixture")
    print("Synthetic replay", audit.reconcile(out / "fixture", 64))
    from z_c2_gdn_dry import LoggedFixture as Spawned

    with (
        patch.object(release, "pod", pod),
        patch.object(release, "fixture", Spawned(out / "processes")),
    ):
        release.exercise(out / "processes")


class LoggedFixture:
    """Exercise the phase journal at all three real process boundaries."""

    def __init__(self, out: Path) -> None:
        self.out = out

    def __call__(self, pipe: Any, stage: str, path: Path, payload: Any) -> None:
        log = Journal(self.out, stage)
        for step in plan(stage)[:-1]:
            log.mark(step)
        release.fixture(pipe, stage, path, payload)
        log.mark("done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", type=Path, required=True)
    main(parser.parse_args().dry_run)
