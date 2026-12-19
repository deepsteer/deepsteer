"""§19.332. A fresh, bitwise verified U copy for the vLLM residency only."""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from c2_qual_data import ADAPTER, GPC, require
from z_c2_dynamic_check import sha
from z_c2_gdn_check import FROZEN as SOURCE

RAW = "base_model.model.model.layers."
SERVED = "base_model.model.model.language_model.layers."
RUNTIME = "language_model.model.layers."
CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
FILES = {WEIGHTS, CONFIG}


def original() -> None:
    """Bind the unchanged HF source directly to its existing manifest."""
    hashes = json.loads(SOURCE.read_text())["sha256"]
    for name in FILES:
        path = ADAPTER / name
        require(
            path.is_file()
            and path.resolve() == path
            and sha(path) == hashes[str(path.relative_to(GPC))],
            "U source",
        )


def mapped(keys: list[str]) -> dict[str, str]:
    """One and only one prefix replacement per original tensor."""
    require(
        len(keys) == len(set(keys)) == 496 and all(x.startswith(RAW) for x in keys), "trainer keys"
    )
    renamed = {x: SERVED + x[len(RAW) :] for x in keys}
    require(len(set(renamed.values())) == 496, "collision")
    return renamed


def verify(src: Path, dst: Path) -> dict[str, str]:
    """Compare every tensor as bytes. Preserve signed zero, shape, dtype and config."""
    import torch
    from safetensors import safe_open

    require(
        src != dst
        and dst.resolve(strict=True) == dst
        and set(x.name for x in dst.iterdir()) == FILES,
        "copy directory",
    )
    for file in FILES:
        p = dst / file
        require(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1, "foreign entry")
    require((src / CONFIG).read_bytes() == (dst / CONFIG).read_bytes(), "configuration bytes")
    with (
        safe_open(str(src / WEIGHTS), framework="pt", device="cpu") as before,
        safe_open(str(dst / WEIGHTS), framework="pt", device="cpu") as after,
    ):
        names = mapped(before.keys())
        require(set(after.keys()) == set(names.values()), "copy keys")
        for a, b in names.items():
            x, y = before.get_tensor(a), after.get_tensor(b)
            require(
                x.dtype == y.dtype
                and x.shape == y.shape
                and torch.equal(x.view(torch.uint8), y.view(torch.uint8)),
                "copy bits",
            )
    return names


def identity(path: Path) -> tuple:
    """Detect stale replacement, symlinks or in-place writes between full byte checks."""

    def stamp(x: Path) -> tuple:
        st = x.lstat()
        return st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_ctime_ns, st.st_mtime_ns

    return stamp(path), stamp(path / CONFIG), stamp(path / WEIGHTS)


class Bound:
    """Keep request routing bound to the verified cold directory through retirement."""

    def __init__(self, folder: Path, names: dict[str, str]) -> None:
        self.folder = folder
        self.names = names
        self.cold = identity(folder)

    def check(self) -> None:
        """Fail on path replacement or file drift."""
        require(
            self.folder.resolve(strict=True) == self.folder and identity(self.folder) == self.cold,
            "copy changed",
        )

    def request(self, request: Any) -> bool:
        """Require the exact canonical path, without accepting alternate names."""
        return request.lora_path == str(self.folder)


@contextmanager
def staged(folder: Path) -> Iterator[Bound]:
    """Create exclusively. Leave any pre-existing directory or link untouched."""
    original()
    require(
        folder.is_absolute()
        and folder.parent.resolve(strict=True) == folder.parent
        and not os.path.lexists(folder),
        "stale served path",
    )
    saved_path = sys.path.copy()
    sys.path.insert(0, str(GPC.parent / "cst_constitutional_steering/scripts"))
    try:
        import pilot_pod_lib as pl
    finally:
        sys.path[:] = saved_path
    require(
        Path(pl.__file__).resolve()
        == GPC.parent / "cst_constitutional_steering/scripts/pilot_pod_lib.py",
        "rename module",
    )
    paths = pl.served_paths()
    require(
        paths["trainer"] == "model.layers" and paths["served"] == "model.language_model.layers",
        "decoder record",
    )
    folder.mkdir(mode=0o700)
    owner = folder.stat()
    try:
        rec = pl.rename_adapter(ADAPTER, folder, paths)
        require(rec == {"keys": 496, "moved": 496, "from": RAW, "to": SERVED}, "rename counts")
        bound = Bound(folder, verify(ADAPTER, folder))
        yield bound
        bound.check()
        original()
        require(verify(ADAPTER, folder) == bound.names, "served drift")
    finally:
        require(not folder.is_symlink() and os.path.samestat(owner, folder.stat()), "copy owner")
        for name in FILES:
            (folder / name).unlink(missing_ok=True)
        folder.rmdir()


def unpacked() -> dict[str, list[str]]:
    """Independently enumerate decoder parents and ordered projections."""
    groups = {}
    for i in range(32):
        stem = RUNTIME + str(i) + "."

        def group(branch: str, packed: str, leaves: str, stem: str = stem) -> None:
            base = stem + branch + "."
            groups[base + packed] = [base + x for x in leaves.split()]

        group("mlp", "gate_up_proj", "gate_proj up_proj")
        group("mlp", "down_proj", "down_proj")
        if i % 4 == 3:
            group("self_attn", "qkv_proj", "q_proj k_proj v_proj")
            group("self_attn", "o_proj", "o_proj")
        else:
            group("linear_attn", "in_proj_qkvz", "in_proj_qkv in_proj_z")
            group("linear_attn", "in_proj_ba", "in_proj_b in_proj_a")
            group("linear_attn", "out_proj", "out_proj")
    return groups


def resolve(
    names: dict[str, str], mapper: Any, parse: Any, packed: dict, wrappers: list[str]
) -> dict:
    """Require exact per-key targets and the actual ordered packed aliases."""
    expected = unpacked()
    require(
        len(wrappers) == len(expected) == 152 and set(wrappers) == set(expected), "full inventory"
    )
    require(packed == {k: v for k, v in expected.items() if len(v) > 1}, "packed aliases")
    targets = {
        (leaf, side) for parts in expected.values() for leaf in parts for side in (True, False)
    }
    require(len(targets) == len(names) == 496 and mapped(list(names)) == names, "bijection")
    rename = mapper.get_rename_mapper()
    for old, new in names.items():
        suffix, kind, end = old[len(RAW) :].rsplit(".", 2)
        pair = parse(new, rename)
        require(
            end == "weight"
            and kind in ("lora_A", "lora_B")
            and pair == (RUNTIME + suffix, kind == "lora_A")
            and pair in targets,
            "parser target",
        )
        targets.remove(pair)
    require(not targets, "unmatched target")
    return dict(
        tensors=496, projections=248, wrappers=152, packed=len(packed), config=True, bits=True
    )
