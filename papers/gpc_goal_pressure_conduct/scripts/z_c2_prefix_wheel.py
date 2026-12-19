"""Offline pinned Qwen and LoRA naming logic. No model construction or execution."""

from __future__ import annotations

import ast
import copy
import hashlib
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

from c2_prefix_copy import SERVED, Bound, resolve, unpacked
from c2_qual_data import require
from z_c2_gdn_wheel import WHEEL


def naming(path: Path) -> dict:
    """Extract the exact methods and class data from the verified release archive."""
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == WHEEL, "wheel")
    env = dict(
        dataclass=dataclass,
        field=field,
        replace=replace,
        copy=copy,
        is_moe_model=lambda model: False,
    )
    with zipfile.ZipFile(path) as z:

        def node(file: str, name: str) -> Any:
            root = ast.parse(z.read("vllm/" + file + ".py"))
            return next(n for n in root.body if getattr(n, "name", None) == name)

        def define(n: Any) -> None:
            exec(compile(ast.Module([n], []), "<pinned>", "exec"), env)

        define(node("model_executor/models/utils", "WeightsMapper"))
        define(node("model_executor/utils", "get_packed_modules_mapping"))
        for name in ("parse_fine_tuned_lora_name", "process_packed_modules_mapping"):
            define(node("lora/utils", name))
        for file, cls in (
            ("qwen3_vl", "Qwen3VLForConditionalGeneration"),
            ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
        ):
            obj = NS()
            for statement in node("model_executor/models/" + file, cls).body:
                if isinstance(statement, (ast.Assign, ast.AnnAssign)):
                    target = (
                        statement.targets[0]
                        if isinstance(statement, ast.Assign)
                        else statement.target
                    )
                    if getattr(target, "id", None) in (
                        "hf_to_vllm_mapper",
                        "packed_modules_mapping",
                    ):
                        val = eval(
                            compile(ast.Expression(statement.value), "<pinned>", "eval"), env
                        )
                        setattr(obj, target.id, val)
            env[cls] = obj
        for file, cls, names in (
            (
                "model_manager",
                "LoRAModelManager",
                ("_register_packed_modules", "_get_lora_layer_weights"),
            ),
            ("lora_model", "LoRAModel", ("get_lora",)),
        ):
            for method in node("lora/" + file, cls).body:
                if isinstance(method, ast.FunctionDef) and method.name in names:
                    define(method)
    return env


def exercise(wheel: Path, bound: Bound) -> dict:
    """Require every constituent and reject two namespaces and a reversed packed order."""
    funcs = naming(wheel)
    model = funcs["Qwen3_5ForConditionalGeneration"]
    mapper = model.hf_to_vllm_mapper
    parse = funcs["parse_fine_tuned_lora_name"]
    manager = NS(
        is_pooling_model=False,
        packed_modules={},
        packed_modules_mapping=funcs["process_packed_modules_mapping"](model),
    )
    parents = list(unpacked())
    for name in parents:
        funcs["_register_packed_modules"](manager, name)
    packed = manager.packed_modules

    def hits(keys: list[str]) -> int:
        entries = {}
        rename = mapper.get_rename_mapper()
        for key in keys:
            target, side = parse(key, rename)
            entries.setdefault(target, set()).add(side)
        lora = NS(loras=entries)
        lora.get_lora = lambda target: funcs["get_lora"](lora, target)
        return sum(
            len(funcs["_get_lora_layer_weights"](manager, lora, leaf) or ())
            for parent in parents
            for leaf in packed.get(parent, [parent])
        )

    wrong = [
        k.replace(SERVED, "base_model.model.model.language_models.layers.")
        for k in bound.names.values()
    ]
    results = [hits(list(bound.names)), hits(wrong), hits(list(bound.names.values()))]
    require(results == [0, 0, 496], "namespace controls")
    report = resolve(bound.names, mapper, parse, packed, parents)
    invalid = copy.deepcopy(packed)
    invalid[next(iter(invalid))].reverse()
    try:
        resolve(bound.names, mapper, parse, invalid, parents)
    except ValueError as e:
        require(str(e) == "packed aliases", "wrong alias check")
    else:
        raise AssertionError("accepted reversed order")
    print("Raw, wrong and served matches", results, report)
    return report
