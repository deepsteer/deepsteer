"""§19.334. Offline catch injection and inherited fixture replay. No model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path
from types import FunctionType, ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import c2_gdn_phases as phases
import c2_prefix_copy as copy
import c2_prefix_route as route
import c2_public_v2 as driver
import c2_residual_math as residual
import c2_trace_faults as faults
import c2_trace_pod as pod
import torch
from c2_qual_data import require
from c2_trace_sites import WHEEL


def inject(out: Path, phase: str, fail: Callable, module: ModuleType = pod) -> dict | None:
    """Drive the real child catch with inert dependencies and no redirected test output."""
    out.mkdir()
    closed = []

    def run(path: Path, dest: Path, tok: object, payload: object, log: phases.Journal) -> None:
        for step in phases.SERVE:
            log.mark(step)
            if step == phase:
                fail()
                raise AssertionError("fault not reached")

    modules = {
        "transformers": NS(AutoTokenizer=NS(from_pretrained=lambda *a, **kw: None)),
        "c2_prefix_worker": NS(run=run),
        "c2_trace_worker": NS(run=run),
    }
    with (
        patch.dict(sys.modules, modules),
        patch.dict(phases.ERRORS),
        patch.object(module, "RUN", out),
        patch.object(os, "dup2"),
        patch.object(torch.cuda, "device_count", return_value=1),
        patch.object(torch.cuda, "get_device_name", return_value="A100"),
    ):
        try:
            module.child(NS(close=lambda: closed.append(True)), "serve", out, None)
        except SystemExit as stop:
            require(stop.code == 1, "exit status")
        else:
            raise AssertionError("missing stop")
    rows = (out / "serve_phases.jsonl").read_text().splitlines()
    roster = phases.plan("serve")
    require(
        [json.loads(r) for r in rows] == [{"phase": v} for v in roster[: roster.index(phase) + 1]]
        and closed == [True],
        "phase drift",
    )
    path = out / "serve_failure.json"
    return json.loads(path.read_text()) if path.exists() else None


def cases() -> dict:
    """Independently exercise the copy, aliases, arithmetic and V2 interception boundaries."""
    wrappers = copy.unpacked()
    packed = {k: v for k, v in wrappers.items() if len(v) > 1}
    wrong = {**packed, next(iter(packed)): list(reversed(next(iter(packed.values()))))}
    keys = [copy.RAW + f"{i}.lora_A.weight" for i in range(496)]
    names = copy.mapped(keys)
    a = torch.ones(1, 2, dtype=torch.bfloat16)
    batch = NS(num_reqs=0, query_start_loc_np=a, req_ids=[])

    def raw() -> None:
        runner = NS(prepare_inputs=None, model=NS(forward=None), sampler=NS(sample=None))
        with driver.Driver.installed(NS(runner=runner, routed=False, batch=None, sample=None)):
            runner.model.forward()  # guard fires before the inert callback

    return {
        "trainer_namespace": ("bind", "rename", lambda: copy.mapped([])),
        "wrapper_set": ("bind", "resolve", lambda: copy.resolve({}, None, None, {}, [])),
        "packed_order": (
            "bind",
            "resolve",
            lambda: copy.resolve({}, None, None, wrong, list(wrappers)),
        ),
        "bijection": (
            "bind",
            "resolve",
            lambda: copy.resolve({}, None, None, packed, list(wrappers)),
        ),
        "parsed_target": (
            "bind",
            "resolve",
            lambda: copy.resolve(
                names, NS(get_rename_mapper=lambda: None), lambda *_: None, packed, list(wrappers)
            ),
        ),
        "span": (
            "controls",
            "route",
            lambda: route.route(NS(runner=None), batch, NS(check=lambda: None)),
        ),
        "target_carry": ("controls", "carry", lambda: residual.check(a.float(), a, a)),
        "dose_format": ("controls", "split", lambda: residual.split((a, a), {0: torch.zeros(3)})),
        "finite_range": (
            "controls",
            "carry",
            lambda: residual.check(a.float() * float("nan"), a, a),
        ),
        "raw_call": ("controls", "forward", raw),
        "sampling_order": (
            "controls",
            "sample",
            lambda: driver.Driver.sample(NS(routed=False, batch=None), a),
        ),
        "readback_coverage": (
            "parity",
            "readback",
            lambda: driver.readback(NS(named_modules=lambda: []), {}),
        ),
    }


def wheel_boundary(out: Path, wheel: Path) -> None:
    """Verify pinned sources, then exercise the actual PEFT validator with inert arguments."""
    key = "vllm.lora.peft_helper"
    selector = "vllm.v1.attention.selector"
    with ZipFile(wheel) as archive:
        for name, digest in WHEEL.items():
            data = archive.read(name.replace(".", "/") + ".py")
            require(hashlib.sha256(data).hexdigest() == digest, "wheel boundary")
        selector_bytes = archive.read(selector.replace(".", "/") + ".py")
        source = archive.read(key.replace(".", "/") + ".py")
    path = out / "vllm/lora/peft_helper.py"
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    package = ModuleType("vllm")
    package.__file__ = str(out / "vllm/__init__.py")
    mod = ModuleType(key)
    mod.__file__ = str(path)
    tree = compile(source, str(path), "exec", dont_inherit=True)
    (code,) = (c for p, c in faults._codes(tree) if p == ("PEFTHelper", "validate_legal"))
    method = FunctionType(code, vars(mod))
    mod.PEFTHelper = type("PEFTHelper", (), {"validate_legal": method})
    obj = NS(_validate_features=lambda: [], r=17, bias="none")

    def invalid() -> None:
        method(obj, NS(max_lora_rank=16))

    # The original Mamba failure boundary is a functools.cache wrapper.
    sel = ModuleType(selector)
    filename = out / "vllm/v1/attention/selector.py"
    filename.parent.mkdir(parents=True)
    filename.write_bytes(selector_bytes)
    sel.__file__ = str(filename)
    tree = compile(selector_bytes, str(filename), "exec", dont_inherit=True)
    (code,) = (c for p, c in faults._codes(tree) if p == ("_cached_get_mamba_attn_backend",))
    sel._cached_get_mamba_attn_backend = cache(FunctionType(code, vars(sel)))
    with patch.dict(sys.modules, {"vllm": package, key: mod, selector: sel}):
        result = inject(
            out / "selector", "construct", lambda: sel._cached_get_mamba_attn_backend(None)
        )
        require(
            result["faults"]
            == [{"class": "assertion", "frames": ["mamba_selector"], "check": "unknown"}],
            "cached selector",
        )
        for case, labels in (("pinned", ["adapter_config"]), ("changed", [])):
            rec = inject(out / case, "bind", invalid)
            require(
                rec
                == {
                    "phase": "bind",
                    "status": "failed",
                    "faults": [{"class": "value", "frames": labels, "check": "unknown"}],
                },
                "loader identity",
            )
            if case == "pinned":
                path.write_bytes(source + b"\n")


def main(out: Path, wheel: Path) -> None:
    """Use the same successful synthetic schedule in the new supervisor."""
    import z_c2_prefix_dry as previous

    with patch.object(previous, "pod", pod):
        previous.main(out, wheel)
    for label, (phase, boundary, fail) in cases().items():
        rec = inject(out / label, phase, fail)
        require(
            rec
            == {
                "phase": phase,
                "status": "failed",
                "faults": [{"class": "value", "frames": [boundary], "check": label}],
            },
            "catch identity",
        )
    wheel_boundary(out, wheel)
    print("Verified independent catch labels and pinned versus modified loader source.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    main(args.dry_run, args.wheel)
