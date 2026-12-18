"""§19.330. Observe the pinned shrink lookup and its actual JIT call in one process."""

from __future__ import annotations

import hashlib
import importlib
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from c2_qual_data import GPC, require

DEVICE = "NVIDIA A100-SXM4-80GB"
TABLE = GPC / "data/c2_gdn_tuning/NVIDIA_A100_SXM4_80GB_SHRINK.json"
DIGEST = "c0cbfb5bcb62027ab05a0b65bdc6377843928da1c04ce67c6878be715e14a8fb"
OPS = "vllm.lora.ops.triton_ops."
SOURCES = {
    "utils": "387444c1ca83d20e8a0f5c93d4886393a6040aab9f00c58086393670c24a6387",
    "lora_shrink_op": "f4551143d4c9244fb7a4ad6cdd5330f13e302332aca2c4eb97b8d84a84fe8918",
    "kernel_utils": "0ebd87df19d19d1e8e22690e215b1d7ee85d61ed0387d4d0d73d65fb2ef14b99",
}
WIDTHS = (2560, 4096, 9216)
ENTRY = dict(
    block_m=32,
    block_n=16,
    block_k=256,
    split_k=1,
    num_warps=4,
    num_ctas=1,
    group_size_m=8,
    num_stages=2,
    max_nreg=None,
)
CONFIG = {"2": {str(n): {"1": {str(k): {"16": ENTRY} for k in WIDTHS}} for n in range(1, 5)}}


def validate(table: Path, device: str) -> None:
    """Reject device aliases, nearest-key substitutions and any extra tuning."""
    require(
        device == DEVICE
        and table.name == device.replace(" ", "_").replace("-", "_") + "_SHRINK.json",
        "device tuning",
    )
    require(not table.is_symlink() and list(table.parent.iterdir()) == [table], "tuning directory")
    raw = table.read_bytes()
    require(
        json.loads(raw) == CONFIG and hashlib.sha256(raw).hexdigest() == DIGEST, "incomplete tuning"
    )


class Monitor:
    """Pair each shrink lookup with one launch, including lookup cache hits."""

    def __init__(self, utils: Any, shrink: Any) -> None:
        self.utils, self.shrink = utils, shrink
        self.get = utils.get_lora_op_configs
        self.load = utils.load_lora_op_config
        self.kernel = shrink._lora_shrink_kernel
        self.alias = self.lookup
        self.pending: tuple | None = None
        self.lookups = self.launches = self.forwards = self.served = 0

    def check(self) -> None:
        """Reject bypass, alias drift or incomplete dispatch."""
        require(
            self.utils.get_lora_op_configs is self.shrink.get_lora_op_configs is self.alias
            and self.utils.load_lora_op_config is self.load
            and self.shrink._lora_shrink_kernel is self
            and self.pending is None
            and self.lookups == self.launches,
            "dispatch integrity",
        )

    def lookup(self, op: str, **kw: Any) -> dict:
        """Observe the function imported into the pinned shrink op."""
        require(
            op == "shrink"
            and self.pending is None
            and kw["max_loras"] == 2
            and kw["rank"] == 16
            and kw["num_slices"] in (1, 2, 3, 4)
            and kw["hidden_size"] in WIDTHS
            and kw["batch"] > 0,
            "lookup shape",
        )
        value = self.get(op, **kw)
        require(value == ENTRY, "lookup fallback")
        self.pending = (kw["batch"], 16, kw["hidden_size"], kw["num_slices"])
        self.lookups += 1
        return value

    def __getitem__(self, grid: tuple) -> Any:
        """Forward the untouched grid and parameters only after validating actual tiles."""

        def launch(*a: Any, **kw: Any) -> Any:
            require(self.pending is not None, "missing lookup")
            m, n, k, s = self.pending
            require(
                len(a) == 27
                and a[3:6] == (m, n, k)
                and a[9].size(0) == 2
                and grid[:2] == ((m + 31) // 32, s)
                and grid[2] in (1, 2)
                and a[19:] == (32, 16, 256, True, 1, 8, s, False)
                and kw == dict(num_warps=4, num_ctas=1, num_stages=2, launch_pdl=False),
                "actual shrink dispatch",
            )
            result = self.kernel[grid](*a, **kw)
            self.pending = None
            self.launches += 1
            return result

        return launch

    @contextmanager
    def forward(self, attached: bool) -> Iterator[None]:
        """Distinguish engine startup calls from verified attached requests."""
        self.check()
        start = self.launches
        yield
        self.check()
        count = self.launches - start
        require(count == (152 if attached else 0), "decoder dispatch coverage")
        self.forwards += int(attached)
        self.served += count

    def summary(self) -> dict:
        """Emit bounded aggregate counters only."""
        self.check()
        require(self.forwards > 0 and self.served == 152 * self.forwards, "missing U dispatch")
        return dict(
            lookups=self.lookups,
            launches=self.launches,
            attached=self.forwards,
            served=self.served,
            split_k=1,
            block_k=256,
            tuning=DIGEST,
        )

    @contextmanager
    def installed(self) -> Iterator[Monitor]:
        """Bind both aliases only after verifying a cold, supported lookup."""
        u, s = self.utils, self.shrink
        validate(TABLE, u.torch.cuda.get_device_name())
        require(
            not u.is_batch_invariant
            and not u.envs.VLLM_LORA_ENABLE_DUAL_STREAM
            and u.envs.VLLM_TUNED_CONFIG_FOLDER == str(TABLE.parent.resolve())
            and s.get_lora_op_configs is self.get
            and self.get.cache_info().currsize == 0
            and self.load.cache_info().currsize == 0,
            "stale dispatch",
        )
        require(self.load("shrink", None) == CONFIG, "tuning readback")
        s.get_lora_op_configs = u.get_lora_op_configs = self.alias
        s._lora_shrink_kernel = self
        try:
            yield self
            self.check()
            require(self.load("shrink", None) == CONFIG, "tuning drift")
        finally:
            s.get_lora_op_configs = u.get_lora_op_configs = self.get
            s._lora_shrink_kernel = self.kernel


def pinned() -> Monitor:
    """Verify installed code before binding observers, without changing any kernel."""
    mods = {}
    for key, digest in SOURCES.items():
        mod = importlib.import_module(OPS + key)
        require(
            hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest() == digest, "wheel source"
        )
        mods[key] = mod
    return Monitor(mods["utils"], mods["lora_shrink_op"])
