#!/usr/bin/env python3
"""The banked checkpoints, verified on the Mac (GPC_PLAN.md §19.69 item 2): after the pull on `cycle/BANKED`, each
checkpoint the pod hashed is re-hashed here, and its config read. Counts and short hashes only.

    z_c2_train_bank_verify.py [--out outputs/c2_train]   # exit 0 only when every banked checkpoint matches
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

GPC = Path(__file__).resolve().parent.parent
POD_ROOT = "/workspace/deepsteer/papers/gpc_goal_pressure_conduct/"


def local(path: str, out: Path) -> Path:
    """A pod path under the results directory, on the Mac."""
    rel = path.split("outputs/c2_train/", 1)[1] if "outputs/c2_train/" in path else path.replace(POD_ROOT, "")
    return out / rel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=GPC / "outputs/c2_train")
    a = ap.parse_args()
    bank = json.loads((a.out / "cycle/bank.json").read_text())
    marker = json.loads((a.out / "cycle/BANKED").read_text())
    rows, ok = {}, bank.get("ok", False)
    for arm, v in bank["arms"].items():
        for k, c in (v.get("checkpoints") or {}).items():
            d = local(c["adapter"], a.out)
            w = d / "adapter_model.safetensors"
            got = hashlib.sha256(w.read_bytes()).hexdigest() if w.exists() else None
            cfg = (d / "adapter_config.json").exists()
            same = got == c["sha256"] == marker.get(f"{arm}|{k}") and cfg
            rows[f"{arm}|{k}"] = {"matches": same, "sha256": (got or "missing")[:12]}
            ok = ok and same
    print(json.dumps({"ok": ok, "checkpoints": rows}, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
