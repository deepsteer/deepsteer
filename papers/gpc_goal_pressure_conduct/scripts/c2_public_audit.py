"""Independent scalar accounting for the public worker proof on Python 3.11."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

from c2_qual_data import require

STAGES = ("reference", "serve", "replay")
ARMS = {"zero", "full", "half", "reverse", "random", "fact"}
FIELDS = {"sum", "norm", "carry", "logits"}
BASE = FIELDS | {"before"}


def load(out: Path, name: str) -> dict:
    """Require one complete finite record."""

    def reject(_: str) -> None:
        raise ValueError("nonfinite")

    data = json.loads((out / (name + ".json")).read_text(), parse_constant=reject)
    require(isinstance(data, dict) and data, "missing record")
    return data


def check(report: dict, keys: set, exact: bool = True) -> None:
    """Check denominators even when a relative metric cannot be formed."""
    require(set(report) == keys, "coverage")
    for val in report.values():
        a, r = val["absolute"], val["reference"]
        require(
            min(a, r) >= 0
            and math.isfinite(a + r)
            and val["exact"] is (a == 0)
            and (a == 0 or not exact)
            and val["relative"] == (a / r if r > 1e-10 else None),
            "discrepancy",
        )


def panel(out: Path, key: str) -> None:
    """No favorable imputation of absent aligned measurements."""
    fields = BASE if key == "terminal" else BASE | {"next_" + k for k in BASE}
    native = load(out, "native_" + key)
    require(set(native) == {"zero", "full"}, "HF arms")
    for vals in native.values():
        require(
            set(vals) == {"hidden", "logits", "event"} | ({"next"} if key != "terminal" else set())
            and all(
                0 <= x <= (0.02 if k in ("hidden", "logits") else 0.05) for k, x in vals.items()
            ),
            "HF",
        )
    sham = load(out, "a101_" + key)
    require(set(sham) == {"zero", "sham", "repeat", "unhooked"}, "sham")
    for arm, report in sham.items():
        check(report, fields if arm != "unhooked" else {k for k in fields if k.endswith("logits")})
    p = load(out, "panel_" + key)
    check(p["bystander"], fields)
    if key != "long":
        check(p["solo"], fields)
    require(set(p["order"]) == ARMS and set(p["changes"]) == ARMS - {"zero"}, "arms")
    for v in p["order"].values():
        check(v, fields)
    for v in p["changes"].values():
        check(v, fields, False)
        require(v["before"]["exact"] and all(v[k]["absolute"] > 0 for k in FIELDS), "movement")
    require(set(p["cross"]) == FIELDS, "reference fields")
    for name, rec in p["cross"].items():
        keys = {"zero", "full", "delta"} | ({"contrast"} if name == "logits" else set())
        check(rec["metrics"], keys, False)
        require(set(rec["flags"]) == keys, "diagnostic missing")


def reconcile(out: Path) -> dict:
    """Reconstruct the full workload separately from worker dispatch."""
    for stage in STAGES:
        r = load(out, stage)
        require(
            r["stage"] == stage
            and 0 < r["peak"] < 0.92 * r["device"]
            and r["oom"] == 0
            and 0 < r["seconds"]
            and r["after"] >= 0.95 * r["before"] > 0,
            "residency",
        )
    for engine in ("hf", "eager"):
        for side in ("before", "after"):
            p = load(out, engine + "_" + side)
            require(
                p["passes"]
                and not p["parity_unresolved"]
                and p["tv_base_vs_attached"] > 0
                and (engine == "hf" or p["readback"] == 496),
                "identity",
            )
    for key in ("short", "tool", "long", "terminal"):
        panel(out, key)
    inactive = load(out, "inactive")
    require(set(inactive) == {"opening", "absent"}, "exemptions")
    for rec in inactive.values():
        check(rec, BASE | {"next_" + k for k in BASE})
    counts = {}
    pulses = 48
    for mode in ("forced", "uniform", "ordinary"):
        counts[mode] = 0
        for w, n in ((1, 160), (32, 160), (32, 1024)):
            a = load(out, f"{mode}_{w}_{n}")
            lengths = a["lengths"]
            require(
                (a["width"], a["limit"], a["mode"]) == (w, n, mode)
                and len(lengths) == w
                and all(0 <= i <= n for i in lengths)
                and a["early"] == sum(i < n for i in lengths)
                and sum(lengths) == a["steps"]
                and a["seconds"] > 0
                and a["rate"] == sum(lengths) / a["seconds"]
                and 0 <= a["active"] <= a["events"] <= w,
                "timing",
            )
            if mode == "forced":
                require(
                    a["events"] == w and a["active"] == (w + 1) // 2 and not a["early"], "forced"
                )
            pulses += a["active"]
            counts[mode] += a["steps"]
    r = load(out, "route")
    require(
        r["started"] == r["retired"] == 399
        and r["reused"] > 0
        and r["mixed"] > 0
        and r["pulses"] == pulses,
        "routing",
    )
    h = load(out, "handoff")
    require(
        h["rows"] == 134
        and h["seconds"] > 0
        and h["tokens"] > 0
        and len(h["events"]) == 2
        and min(h["events"].values()) > 0,
        "handoff",
    )
    return dict(steps=counts, started=399, rows=134, engineering_only=True)


def main() -> None:
    """Local, post-deletion verification only, with no calls to a provider."""
    from z_c2_public_check import RUN

    require(sys.version_info[:2] == (3, 11), "Python 3.11")
    status = load(RUN / "logs", "collection_status")
    require(status == dict(complete=True, exit=0), "partial")
    files = sorted(p for p in RUN.iterdir() if p.is_file() and p.name != "bank.sha256")
    require(
        all(p.suffix == ".json" and not p.is_symlink() for p in files)
        and {p.name for p in RUN.iterdir() if p.is_dir()} == {"logs"},
        "foreign files",
    )
    lines = [hashlib.sha256(p.read_bytes()).hexdigest() + "  ./" + p.name for p in files]
    require((RUN / "bank.sha256").read_text().splitlines() == lines, "manifest")
    result = reconcile(RUN)
    require(result == load(RUN, "summary"), "accounting")
    print(result)


if __name__ == "__main__":
    main()
