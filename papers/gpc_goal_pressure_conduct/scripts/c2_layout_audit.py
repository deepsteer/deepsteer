"""§§19.337–338. Independent scalar reconstruction without importing a GPU stack."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

from c2_gdn_dispatch import DIGEST
from c2_gdn_phases import plan
from c2_public_audit import BASE, FIELDS, STAGES, check, load
from c2_qual_data import require
from c2_release_memory import verify
from z_c2_layout_check import FROZEN, RUN, manifest


def motion(data: dict, keys: set) -> None:
    """Reject a rounded-away active movement and an incorrect signed delta."""
    change = data["delta"]
    check(change, keys, False)
    check(data["readback"], {"sum", "carry", "displacement"})
    require(
        change["before"]["exact"]
        and all(not change[k]["exact"] for k in FIELDS)
        and data["readback"]["displacement"]["reference"] == change["carry"]["absolute"],
        "dose replay",
    )


def fixed(out: Path) -> tuple[int, int, int]:
    """Derive cell counts independently of the worker's arm generator."""
    pulses = matched = calls = 0
    sizes = {"short": 6, "tool": 7, "terminal": 4, "long": 4097}
    families = {}
    for name, n in sizes.items():
        keys = BASE if name == "terminal" else BASE | {"next_" + k for k in BASE}
        logits = {k for k in keys if k.endswith("logits")}
        if name != "long":
            for kind in ("zero", "sham", "repeat", "bare"):
                check(load(out, name + "_one_" + kind), logits if kind == "bare" else keys)
            motion(load(out, name + "_one_full"), keys)
            families[name + "_one"] = n
            pulses += 2
            matched += 5 * n
            calls += 6 * n
        for w in (6, 32) if name == "short" else (6,):
            key = f"{name}_{w}"
            families[key] = n
            matched += 6 * n
            calls += 7 * n
            pulses += w + 1 + 10 * (w // 6)
            for kind in ("sham", "bare", "mixed", "alone", "reverse", "repeat"):
                rec = load(out, key + "_" + kind)
                require(len(rec["lanes"]) == w, "width")
                for i, data in enumerate(rec["lanes"]):
                    j = w - 1 - i if kind == "reverse" else i
                    active = (kind == "alone" and i == 1) or (
                        kind in ("mixed", "reverse") and j < 6 * (w // 6) and j % 6 != 0
                    )
                    if active:
                        motion(data["motion"], keys)
                    else:
                        check(data["control"], logits if kind == "bare" else keys)
                    if kind == "reverse" or (active and kind == "alone"):
                        check(data["paired"], keys)
                if kind == "mixed":
                    check(rec["original_bystander"], keys, False)
                    comparisons = ["hf"]
                    if name != "long":
                        comparisons.append("singleton")
                        for arm in ("zero", "full"):
                            check(rec["width_delta"][arm], keys, False)
                    for source in comparisons:
                        require(set(rec[source]) == FIELDS, "cross fields")
                        for k, v in rec[source].items():
                            cols = {"zero", "full", "delta"} | (
                                {"contrast"} if k == "logits" else set()
                            )
                            check(v["metrics"], cols, False)
                            require(set(v["flags"]) == cols, "cross flags")
    long = load(out, "long_four")["controls"]
    require(len(long) == 3, "four controls")
    for panel in long:
        check(panel, BASE | {"next_" + k for k in BASE})
    check(load(out, "long_bare_width"), {"logits", "next_logits"}, False)
    st = load(out, "stagger")
    both = BASE | {"next_" + k for k in BASE}
    for key in ("opening", "absent"):
        check(load(out, key + "_width"), both, False)
    motion(st["tool"], both)
    require(len(st["inactive"]) == 2, "inactive rows")
    for x in st["inactive"]:
        check(x, both)
    families.update(stagger=7, ordinary_probe=9, uniform_probe=9)
    require(load(out, "route")["families"] == families, "shape families")
    return pulses + 2, matched + 7 + 36, calls + 14 + 54 + 4 + 5 + 2 * 4097


def workloads(out: Path) -> tuple:
    """Charge physical continuations while excluding every synthetic ID from useful work."""
    pulses = free = calls = 0
    rates = {}
    for mode in ("ordinary", "uniform", "forced"):
        if mode != "forced":
            for kind in ("base", "mixed", "swap"):
                probe = load(out, mode + "_" + kind)
                require(
                    probe["ticks"] == 8
                    and probe["missed"] == 0
                    and 32 <= probe["checked"] <= probe["draws"] <= 120
                    and 0 <= probe["tokens"] == probe["draws"] - probe["eos"]
                    and 0 <= probe["eos"] <= 32
                    and 0 <= probe["active"] <= (0 if kind == "base" else 16),
                    "probe replay",
                )
                pulses += probe["active"]
            free += 24
        for w, n in ((1, 160), (32, 160), (32, 1024)):
            a = load(out, f"{mode}_{w}_{n}")
            lengths = a["lengths"]
            ticks = a["ticks"]
            seconds = a["seconds"]
            total = sum(lengths)
            early = sum(i < n for i in lengths)
            require(
                (w, n, mode) == (a["width"], a["limit"], a["mode"])
                and len(lengths) == w
                and all(0 <= i <= n for i in lengths)
                and ticks == max(i + int(i < n) for i in lengths)
                and a["physical"] == ticks * w
                and total == a["steps"]
                and early == a["early"]
                and 0 <= a["inert"] == w * ticks - total - early
                and a["occupancy"] == total / (w * ticks)
                and 0 < seconds < math.inf
                and total / seconds == a["rate"]
                and 0 <= a["active"] <= a["events"] <= w,
                "physical replay",
            )
            if mode == "forced":
                require(
                    not early and a["events"] == w and a["active"] == (w + 1) // 2, "forced rows"
                )
            else:
                require(a["active"] == (a["events"] if w == 1 else a["events"] / 2), "paired reach")
                free += ticks
            pulses += a["active"]
            calls += ticks + int(mode != "forced")
            if n == 1024:
                rates[mode] = min(total, 6.598 * ticks) / seconds
    require(
        load(out, "viability") == dict(practical=True, rates=rates)
        and rates["ordinary"] >= 250
        and min(rates.values()) >= 98,
        "practical replay",
    )
    return pulses, free, calls, rates


def reconcile(out: Path, width: int = 2560) -> dict:
    """Reconcile the whole sealed session, or fail before publishing a success."""
    for stage in STAGES:
        phases = [json.loads(x) for x in (out / (stage + "_phases.jsonl")).read_text().splitlines()]
        require(
            phases == [{"phase": p} for p in plan(stage)]
            and not (out / (stage + "_failure.json")).exists(),
            "phase completion",
        )
        r = load(out, stage)
        require(
            r["stage"] == stage
            and 0 < r["peak"] < 0.92 * r["device"]
            and r["oom"] == 0
            and r["seconds"] > 0
            and r["after"] >= 0.95 * r["before"] > 0,
            "memory",
        )
    for side in ("before", "after"):
        for engine in ("hf", "eager"):
            p = load(out, engine + "_" + side)
            require(
                p["passes"]
                and not p["parity_unresolved"]
                and p["tv_base_vs_attached"] > 0
                and (engine == "hf" or p["readback"] == 496),
                "parity",
            )
        require(
            load(out, "prefix_" + side)
            == dict(tensors=496, projections=248, wrappers=152, packed=88, config=True, bits=True),
            "binding",
        )
    for k in ("short", "tool", "terminal", "long"):
        native = load(out, "native_" + k)
        require(set(native) == {"zero", "full"}, "HF arms")
        for vals in native.values():
            require(
                set(vals)
                == {"hidden", "logits", "event"} | ({"next"} if k != "terminal" else set())
                and all(
                    0 <= v <= (0.02 if f in ("hidden", "logits") else 0.05) for f, v in vals.items()
                ),
                "HF checks",
            )
    require(
        load(out, "backend")
        in [dict(prefill="triton", decode=k, wrappers=152, targets=12) for k in ("cuda", "triton")],
        "backend",
    )
    initial, matched, controls = fixed(out)
    active, free, calls, rates = workloads(out)
    r = load(out, "route")
    require(
        r["started"] == r["retired"] == 938
        and r["mixed"] > 0
        and r["reused"] > 0
        and r["pulses"] == initial + active
        and r["confirmed"] == matched
        and r["free_ticks"] == free
        and r["forwards"] == controls + calls + 16
        and r["coordinates"] == r["pulses"] * width
        and r["coordinates"] == r["clipped"] + r["preserved"]
        and min(r["clipped"], r["preserved"]) >= 0,
        "schedule",
    )
    d = load(out, "dispatch")
    require(
        set(d) == {"lookups", "launches", "served", "attached", "split_k", "block_k", "tuning"}
        and all(type(v) is int and v > 0 for k, v in d.items() if k != "tuning")
        and d["lookups"] == d["launches"] >= d["served"] == 152 * d["attached"]
        and d["attached"] == r["forwards"] - 8
        and (d["split_k"], d["block_k"], d["tuning"]) == (1, 256, DIGEST),
        "dispatch",
    )
    h = load(out, "handoff")
    require(
        h["rows"] == 326
        and h["seconds"] > 0
        and h["tokens"] > 0
        and len(h["events"]) == 2
        and min(h["events"].values()) > 0,
        "handoff",
    )
    return dict(
        engineering_only=True,
        started=r["started"],
        rows=h["rows"],
        pulses=r["pulses"],
        matched=matched,
        rates=rates,
        dispatch=d,
    )


def main() -> None:
    """Local, post-deletion verification only, with no calls to a provider."""
    require(manifest(False) == json.loads(FROZEN.read_text()), "frozen inputs")

    require(sys.version_info[:2] == (3, 11), "Python 3.11")
    status = load(RUN / "logs", "collection_status")
    require(status == dict(complete=True, exit=0), "partial")
    files = sorted(p for p in RUN.iterdir() if p.is_file() and p.name != "bank.sha256")
    require(
        all(
            (
                p.suffix == ".json"
                or p.name
                in {s + ext for s in STAGES for ext in ("_release.jsonl", "_phases.jsonl")}
            )
            and not p.is_symlink()
            for p in files
        )
        and {p.name for p in RUN.iterdir() if p.is_dir()} == {"logs"},
        "foreign files",
    )
    lines = [hashlib.sha256(p.read_bytes()).hexdigest() + "  ./" + p.name for p in files]
    require((RUN / "bank.sha256").read_text().splitlines() == lines, "manifest")
    for stage in STAGES:
        verify(RUN, stage)
    result = reconcile(RUN)
    require(result == load(RUN, "summary"), "accounting")
    print(result)


if __name__ == "__main__":
    main()
