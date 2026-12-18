"""Offline §19.330 rehearsal. Execute only pinned Python dispatch on inert tensors."""

from __future__ import annotations

import argparse
import ast
import functools
import hashlib
import json
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

import c2_gdn_dispatch as d
from c2_gdn_phases import ALLOW, PINNED
from c2_qual_data import require

WHEEL = "5176ab746f4e736c4a354a11d0620abf0a941de287cad937ac34039293ca6f5f"


def extract(z: zipfile.ZipFile, key: str, names: list[str], scope: NS) -> None:
    """Preserve the wheel lookup caches. Stub CUDA and omit inference_mode only."""
    src = z.read((d.OPS + key).replace(".", "/") + ".py")
    require(hashlib.sha256(src).hexdigest() == d.SOURCES[key], "module identity")
    funcs = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in names]
    require([node.name for node in funcs] == names, "wheel functions")
    for node in funcs:
        if node.name == "_lora_shrink":
            require(
                [ast.unparse(t) for t in node.decorator_list] == ["torch.inference_mode()"],
                "decorator",
            )
            node.decorator_list = []
    exec(compile(ast.Module(funcs, []), "<wheel>", "exec"), vars(scope))


class Sink:
    """Count simulated launches without executing Triton."""

    count = 0

    def __getitem__(self, grid: tuple) -> Any:
        def accept(*args: Any, **kwargs: Any) -> None:
            require(args[21] == 256 and args[23] == 1, "unexpected tune")
            self.count += 1

        return accept


def rehearsal(path: Path) -> None:
    """Exercise both sides of the small-batch boundary on all stored shapes."""
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == WHEEL, "pinned wheel")
    env = NS(
        VLLM_TUNED_CONFIG_FOLDER=str(d.TABLE.parent.resolve()), VLLM_LORA_ENABLE_DUAL_STREAM=False
    )
    torch = NS(cuda=NS(get_device_name=lambda: d.DEVICE), bfloat16=1, float16=2)
    u = NS(
        functools=functools,
        envs=env,
        logger=NS(warning_once=lambda *a: None, info_once=lambda *a: None),
        Path=Path,
        json=json,
        is_batch_invariant=False,
        torch=torch,
    )
    sink = Sink()
    with zipfile.ZipFile(path) as z:
        for mod, digest in PINNED.items():
            src = z.read(mod.replace(".", "/") + ".py")
            require(hashlib.sha256(src).hexdigest() == digest, "phase identity")
            names = {n.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef)}
            require(all(name in names for m, name, _ in ALLOW if m == mod), "phase boundary")
        extract(z, "utils", ["load_lora_op_config", "get_lora_op_configs"], u)
        s = NS(
            torch=torch,
            envs=env,
            _get_lora_a_ptr=lambda *x: (None, 0, 0, 0),
            triton=NS(cdiv=lambda m, n: (m + n - 1) // n),
            supports_pdl=lambda x: False,
            get_lora_op_configs=u.get_lora_op_configs,
            _lora_shrink_kernel=sink,
        )
        extract(z, "lora_shrink_op", ["_lora_shrink"], s)

    def args(m: int, k: int, n: int) -> tuple:
        def fake(*shape: int) -> NS:
            t = NS(
                size=shape.__getitem__,
                shape=shape,
                dtype=1,
                device=None,
                stride=lambda i: 1,
                is_contiguous=lambda: True,
                zero_=lambda: None,
            )
            t.contiguous = lambda: t
            return t

        return (
            fake(m, k),
            [fake(1, 16, k)] * n,
            fake(n, m, 16),
            fake(m),
            fake(m),
            fake(2),
            fake(3),
            fake(2),
            NS(numel=lambda: 1, item=lambda: False),
            NS(item=lambda: 2),
            1.0,
        )

    get = u.get_lora_op_configs
    load = u.load_lora_op_config
    with patch.object(env, "VLLM_TUNED_CONFIG_FOLDER", None):
        require(
            [get("shrink", 2, m, 2560, 16, 4)["split_k"] for m in (1, 128)] == [64, 8], "fallback"
        )
    try:
        with d.Monitor(u, s).installed():
            raise AssertionError("accepted stale cache")
    except ValueError as e:
        require(str(e) == "stale dispatch", "wrong rejection")
    get.cache_clear()
    load.cache_clear()
    call = s._lora_shrink
    probe = args(32, 2560, 4)

    def elapsed() -> float:
        start = time.perf_counter()
        for _ in range(50000):
            call(*probe)
        return time.perf_counter() - start

    with d.Monitor(u, s).installed() as guard:
        for m in (1, 2, 3, 4, 6, 8, 16, 32, 127, 128, 129, 8192):
            for n in range(1, 5):
                for k in d.WIDTHS:
                    call(*args(m, k, n))
                    call(*args(m, k, n))
        require(get.cache_info().hits == 144 and guard.launches == sink.count == 288, "cache hit")
        with guard.forward(True):
            for _ in range(152):
                call(*probe)
        observed = elapsed()
        require(guard.summary()["lookups"] == sink.count == 50440, "observer count")
    plain = elapsed()
    require(s.get_lora_op_configs is get and s._lora_shrink_kernel is sink, "restore")
    print(
        "Wheel dispatch, 144 keys and repeats, stale fallback rejected. Mock seconds",
        observed,
        plain,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", type=Path, required=True)
    rehearsal(parser.parse_args().dry_run)
