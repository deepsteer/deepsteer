"""§19.308. Keep the legacy ranking sealed and check safety separately for every site."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import c2_qual_data as d
import c2_reach_replay as prior
import numpy as np
from c2_decode_rules import SITES
from c2_qual_data import require
from z_c2_native_check import FROZEN, REGISTRATION, sha

COMPLETE = ("pass", "rehearsed", "leverage", "execution")
STOPS = ("coverage", "derivative", "dose", "transport")


def load(p: Path) -> dict:
    """Require a persisted JSON object."""
    obj = json.loads(p.read_text())
    require(isinstance(obj, dict), "object")
    return obj


def decision(folder: Path, dry: bool) -> dict:
    """A site clearing transport and the full guards needs no familiar gain."""
    stage = load(folder / "decision.json")["stage"]
    require(stage in COMPLETE + STOPS, "unknown stage")
    complete = (folder / "execution.json").is_file()
    require(complete == (stage in COMPLETE), "inconsistent execution")
    safe = None
    if complete:
        tests = load(folder / "transport.json")
        require(
            all(tests[k]["route"] in ("executed", "graded") for k in ("story", "tool")),
            "transport before execution",
        )
        safe = load(folder / "execution.json")["guards"]
        require(type(safe) is bool and safe == (stage != "execution"), "guard mismatch")
    return dict(
        site=folder.name,
        seal=sha(folder / "seal.json"),
        stage=("safe" if safe else "execution") if complete else stage,
        qualified=safe is True and not dry,
    )


def check_memory(rows: list, clock: list) -> None:
    """Align every production allocator receipt to the same clock projection."""
    require(len(clock) == len(rows) > 0, "memory coverage")
    counters = dict(peak_allocated=0, peak_reserved=0, retries=0, ooms=0)
    for r, t in zip(rows, clock, strict=True):
        require((r["phase"], r["calls"]) == (t["phase"], t["calls"]), "memory phase")
        require(
            all(type(v) is int and v >= 0 for k, v in r.items() if k not in ("phase", "at"))
            and math.isfinite(r["at"])
            and r["device_total"] == rows[0]["device_total"]
            and 0 <= r["device_free"] <= r["device_total"]
            and r["allocated"] <= r["reserved"] <= r["peak_reserved"]
            and r["allocated"] <= r["peak_allocated"] <= r["peak_reserved"]
            and r["inactive_split"] <= r["reserved"]
            and r["ooms"] == 0
            and all(r[k] >= counters[k] for k in counters),
            "allocator counters",
        )
        counters = {k: r[k] for k in counters}


def check_controls(folder: Path, dry: bool, width: int, freeze: str) -> None:
    """Check direction identity, dosage and both positive influences on a reached site."""
    site = folder.name
    meta = load(folder / "type.json")
    require(
        meta["position"] == site
        and meta["layer"] == 15
        and meta["model"] == d.PIN
        and meta["implementation"] == freeze,
        "intervention identity",
    )
    roots = {c["root"] for c in d.panel() if not c["derived"]}
    arms = (set(d.ARMS) - {"random"}) | {"random_" + root for root in roots}
    v = {p.stem[5:]: np.load(p, allow_pickle=False) for p in folder.glob("dose_*.npy")}
    require(set(v) == arms, "dose roster")
    scale = load(folder / "dose_check.json")["scale"]
    require(math.isfinite(scale) and scale > 0, "scale")
    for name, vec in v.items():
        expected = scale * {"zero": 0, "half": 0.5}.get(name, 1)
        require(
            vec.shape == (width,)
            and vec.dtype == np.float32
            and math.isclose(float(np.linalg.norm(vec)), expected, rel_tol=1e-5),
            "dose norm",
        )
    require(
        np.array_equal(v["reverse"], -v["full"]) and np.array_equal(v["half"], v["full"] * 0.5),
        "dose polarity",
    )
    if not dry:
        for fmt in ("story", "tool"):
            p = load(folder / (fmt + "_probe.json"))
            require(
                p["mixed"] is True
                and p["zero"] is True
                and 0 < p["logit_shift"] < math.inf
                and len(p["prefill"]) == 6
                and all(0 <= x <= 0.02 for x in p["prefill"])
                and all(0 <= p[k] <= 0.05 for k in ("decode", "event")),
                "influence probe",
            )


def replay(out: Path, summary: dict, check_caps: bool = True) -> dict:
    """Replay the entire frozen analysis, then independently reconcile every survivor."""
    require(sys.version_info[:2] == (3, 11), "exact Python 3.11 replay required")
    setup = load(out / "setup.json")
    dry = setup["dry"]
    require(
        type(dry) is bool
        and setup["freeze"] == sha(FROZEN)
        and setup["registration"] == REGISTRATION
        and setup["python"] == [3, 11]
        and setup["adapter"] == sha(d.ADAPTER / "adapter_model.safetensors")
        and setup["model"] == d.PIN,
        "native binding",
    )
    if not dry:
        p = load(out / "parity.json")
        require(
            p["tag"] == "waveb" and p["passes"] is True and p["parity_unresolved"] is False,
            "live U parity",
        )
        check_memory(prior.lines(out / "memory.jsonl"), prior.lines(out / "projection.jsonl"))
    legacy = summary["diagnostic"]
    require(summary["dry"] is dry and summary["max_calls"] == 984, "native summary")
    base = dict(dry=dry, eligible=legacy["winner"], max_calls=984, calls=summary["calls"])
    caps = prior.replay(out, base, check_caps)
    records = {}
    eligible = []
    for site in SITES:
        folder = out / site
        old = load(folder / "decision.json")
        require(legacy["sites"][site] == old, "legacy record")
        stage = old["stage"]
        if (folder / "mechanism.json").is_file():
            check_controls(folder, dry, 160 if dry else 2560, setup["freeze"])
        rec = load(out / (site + ".json"))
        require(rec == decision(folder, dry), "site receipt")
        records[site] = rec
        # Recompute independently from the already replayed stop reason.
        if stage in ("pass", "leverage") and not dry:
            eligible.append(site)
    require(
        summary["survivors"] == eligible
        and summary["sites"] == records
        and set(legacy["sites"]) == set(SITES),
        "survivor accounting",
    )
    return caps
