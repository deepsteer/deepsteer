"""§19.330. Finite vocabulary receipts for startup faults."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import TracebackType

from c2_qual_data import require

# Fixed labels only, even for unrecognized exceptions.
ALLOW = (
    ("c2_gdn_dispatch", "lookup", "lookup"),
    ("c2_gdn_dispatch", "launch", "launch"),
    ("c2_gdn_dispatch", "installed", "tuning"),
    ("c2_gdn_dispatch", "forward", "coverage"),
    ("c2_gdn_worker", "inventory", "wrappers"),
    ("c2_public_v2", "readback", "readback"),
    ("vllm.v1.engine.llm_engine", "from_engine_args", "constructor"),
    ("vllm.engine.arg_utils", "create_engine_config", "configuration"),
    ("vllm.v1.worker.gpu_worker", "init_device", "device"),
    ("vllm.v1.worker.gpu.model_runner", "load_model", "load"),
    ("vllm.v1.worker.gpu.model_runner", "profile_run", "profile"),
    ("vllm.v1.engine.core", "_initialize_kv_caches", "cache_init"),
    ("vllm.v1.worker.gpu.model_runner", "initialize_kv_cache", "cache_bind"),
    ("vllm.v1.worker.gpu.attn_utils", "init_attn_backend", "backend"),
    ("vllm.v1.attention.selector", "_cached_get_mamba_attn_backend", "mamba_selector"),
    ("vllm.v1.worker.gpu_worker", "compile_or_warm_up_model", "warmup"),
    ("vllm.lora.model_manager", "activate_adapter", "adapter"),
    ("vllm.v1.worker.gpu.sample.sampler", "sample", "sampler"),
)
SERVE = ("dispatch", "construct", "bind", "parity", "controls", "timing", "final")
PHASES = ("imports", "tokenizer", "worker", *SERVE, "synchronize", "transfer", "done")
ERRORS = {
    RuntimeError: "runtime",
    ValueError: "value",
    AssertionError: "assertion",
    ImportError: "import",
    ModuleNotFoundError: "module",
    MemoryError: "memory",
    TypeError: "type",
    KeyError: "key",
    OSError: "os",
    TimeoutError: "timeout",
}

PINNED = {
    "vllm.v1.engine.llm_engine": (
        "fd838313336aff1734a435f606bbdc705ee7efac94c479e26c2cc87eee0f82a8"
    ),
    "vllm.engine.arg_utils": ("95be1adb96f55933f6a52260c8cb2181d04707401ca21d97c33108c5ab58f3ac"),
    "vllm.v1.worker.gpu_worker": (
        "43bd01925cd84f7d8a1d4a2ec30e289014a485fe4492a5343cbc893e8ed2f518"
    ),
    "vllm.v1.worker.gpu.model_runner": (
        "725c47114e148ade3a26b4cc9c5f7295588fdd387afc3cb5fdb2d16513a1bb5c"
    ),
    "vllm.v1.engine.core": ("f116962c35d9d312b20b0b76c34a8cdaa6d3f1d31f2036db4e123957d2d1555b"),
    "vllm.v1.worker.gpu.attn_utils": (
        "0f9df8b0153bd0a2720ee957f6cd1600b9d865eb12b7bf432501ffaa12fb6a9c"
    ),
    "vllm.v1.attention.selector": (
        "30cd098367da4795e092035b7ba0287ba5acc4cc080f8275a6f048d7fa7c7028"
    ),
    "vllm.lora.model_manager": ("4984372726582b9ef10756d4f859e975d1c813116f373bfd8826d9be937a1e3b"),
    "vllm.v1.worker.gpu.sample.sampler": (
        "ddbcdab46010bf38a5fab9b9b6a2deed2ec5e883ebfe81e83f6d22f41e546771"
    ),
}


def trusted(module: str, filename: str) -> bool:
    """Match the installed wheel source or frozen project module exactly."""
    try:
        if module in PINNED:
            root = Path(sys.modules["vllm"].__file__).resolve().parent.parent
            expected = root / (module.replace(".", "/") + ".py")
            return (
                Path(filename).resolve() == expected
                and hashlib.sha256(expected.read_bytes()).hexdigest() == PINNED[module]
            )
        return Path(filename).resolve() == Path(__file__).resolve().with_name(module + ".py")
    except (KeyError, TypeError, AttributeError, RuntimeError, ValueError, OSError):
        return False


def frames(tb: TracebackType | None) -> list[str]:
    """Only emit a known label, never a value derived from a string or a line of code."""
    labels = []
    for _ in range(80):
        if tb is None:
            break
        frame = tb.tb_frame
        name = frame.f_globals.get("__name__")
        code = frame.f_code
        if type(name) is str:
            for module, func, tag in ALLOW:
                if module == name and code.co_name == func and trusted(module, code.co_filename):
                    labels.append(tag)
        tb = tb.tb_next
    return labels[-6:]


def receipt(phase: str, error: BaseException) -> dict:
    """Use explicit exception causes only. Keep the deepest allowed boundary per link."""
    causes = []
    for _ in range(3):
        causes.append(
            {"class": ERRORS.get(type(error), "other"), "frames": frames(error.__traceback__)}
        )
        if error.__cause__ is None:
            break
        error = error.__cause__
    return {
        "phase": phase if type(phase) is str and phase in PHASES else "unknown",
        "status": "failed",
        "faults": causes,
    }


def plan(stage: str) -> tuple:
    """Complete ordered phase roster per child process."""
    require(stage in ("reference", "serve", "replay"), "unknown stage")
    return PHASES if stage == "serve" else PHASES[:3] + PHASES[-3:]


class Journal:
    """Fsync the current boundary before starting a potentially failing step."""

    def __init__(self, out: Path, stage: str) -> None:
        self.steps = plan(stage)
        self.file = out / (stage + "_phases.jsonl")
        self.index = 0
        self.phase = "unknown"

    def mark(self, phase: str) -> None:
        """Accept only the next fixed phase."""
        require(type(phase) is str and phase == self.steps[self.index], "phase order")
        with self.file.open("a" if self.index else "x") as f:
            f.write(json.dumps({"phase": phase}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.phase = phase
        self.index += 1
