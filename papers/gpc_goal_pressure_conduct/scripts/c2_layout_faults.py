"""§19.337. Failure-only discrimination. No stringification of exception data."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from dis import opmap
from functools import _lru_cache_wrapper
from pathlib import Path
from types import CodeType, FunctionType, ModuleType, TracebackType

from c2_gdn_phases import ERRORS, PHASES
from c2_layout_sites import BOUNDARIES, NEW, SITES, WHEEL
from z_c2_layout_check import PARENT, parent


def _codes(root: CodeType, path: tuple = ()) -> Iterator[tuple[tuple, CodeType]]:
    for child in root.co_consts:
        if type(child) is CodeType:
            names = (*path, child.co_name)
            yield names, child
            yield from _codes(child, names)


def _bound(ns: dict, path: tuple, code: CodeType) -> bool:
    """Require live object identity, including methods, decorators and nested callbacks."""
    obj = ns.get(path[0])
    if issubclass(type(obj), type) and len(path) > 1:
        obj = type.__getattribute__(obj, "__dict__").get(path[1])
    if type(obj) is staticmethod or type(obj) is classmethod:
        obj = obj.__func__
    for _ in range(6):
        if type(obj) is _lru_cache_wrapper:
            obj = vars(obj).get("__wrapped__")
        if type(obj) is not FunctionType:
            return False
        if obj.__globals__ is ns and (
            obj.__code__ is code or any(c is code for _, c in _codes(obj.__code__))
        ):
            return True
        obj = vars(obj).get("__wrapped__")
    return False


def _project() -> dict:
    raw = parent.FROZEN.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PARENT:
        return {}
    frozen = json.loads(raw)["sha256"]
    return {name: frozen[f"scripts/{name}.py"] for name in SITES if name not in NEW} | NEW


def _trusted(tb: TracebackType, pins: dict, cache: dict) -> str | None:
    """Match the frame namespace, canonical file, digest and actual executed function."""
    frame = tb.tb_frame
    ns, code = frame.f_globals, frame.f_code
    key = ns.get("__name__")
    if type(key) is not str:
        return None
    mod = sys.modules.get(key)
    if type(mod) is not ModuleType:
        return None
    # spawn copies the entry module namespace. Only accept its actual bound child.
    if key == "__mp_main__" and code.co_name == "child":
        name = "c2_layout_pod"
        if vars(mod).get("child") is not ns.get("child"):
            return None
    elif vars(mod) is ns:
        name = key
    else:
        return None
    if name in WHEEL:
        package = sys.modules.get("vllm")
        if type(package) is not ModuleType:
            return None
        root = Path(vars(package)["__file__"]).resolve().parent.parent
        expected = root / (name.replace(".", "/") + ".py")
    elif name in SITES:
        expected = Path(__file__).resolve().with_name(name + ".py")
    else:
        return None
    if (
        type(ns.get("__file__")) is not str
        or Path(ns["__file__"]).resolve() != expected
        or Path(code.co_filename).resolve() != expected
    ):
        return None
    if name not in cache:
        source = expected.read_bytes()
        if hashlib.sha256(source).hexdigest() != pins.get(name):
            return None
        cache[name] = compile(source, code.co_filename, "exec", dont_inherit=True)
    for path, ref in _codes(cache[name]):
        if (
            code.co_name == ref.co_name
            and code.co_firstlineno == ref.co_firstlineno
            and code == ref
            and code.co_code == ref.co_code
            and code.co_linetable == ref.co_linetable
            and getattr(code, "co_qualname", None) == getattr(ref, "co_qualname", None)
            and _bound(ns, path, code)
        ):
            return name
    return None


def _cause(error: BaseException, pins: dict, cache: dict) -> dict:
    labels = []
    check = "unknown"
    tb = BaseException.__traceback__.__get__(error)
    caller = None
    for _ in range(80):
        if tb is None:
            break
        try:
            module = _trusted(tb, pins, cache)
        except BaseException:
            module = None
        code = tb.tb_frame.f_code
        boundary = BOUNDARIES.get((module, code.co_name))
        if boundary:
            labels.append(boundary)
        # Only an actual guard raise, immediately below a known call site.
        # Nearby exceptions, implicit context and traversal alone get no assertion tag.
        if (
            type(error) is ValueError
            and tb.tb_next is None
            and module == "c2_qual_data"
            and code.co_name == "require"
            and tb.tb_lasti >= 0
            and code.co_code[tb.tb_lasti] == opmap["RAISE_VARARGS"]
            and caller
        ):
            check = caller
        # A synthetic traceback can supply an arbitrary tb_lineno. Derive
        # the call site from this verified code object's instruction table.
        caller = None
        if module in SITES and tb.tb_next is not None:
            for start, end, line in code.co_lines():
                if start <= tb.tb_lasti < end and line == tb.tb_lineno:
                    caller = SITES[module].get(line)
                    break
        tb = tb.tb_next
    category = next((v for k, v in ERRORS.items() if type(error) is k), "other")
    return {"class": category, "frames": labels[-6:], "check": check}


def receipt(phase: str, error: BaseException) -> dict:
    """Bound output to literal tags. Never invoke user-defined exception accessors."""
    pins = _project() | WHEEL
    cache: dict = {}
    causes = []
    for _ in range(3):
        causes.append(_cause(error, pins, cache))
        error = BaseException.__cause__.__get__(error)
        if error is None:
            break
    phase = phase if type(phase) is str and phase in PHASES else "unknown"
    return {"phase": phase, "status": "failed", "faults": causes}
