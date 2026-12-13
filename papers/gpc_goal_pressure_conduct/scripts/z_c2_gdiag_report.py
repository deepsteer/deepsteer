"""Reconcile the private §19.247 vector bank on CPU after download, including partials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import c2_gdiag as diag
import torch


def report(out: Path, destination: Path) -> None:
    """Check all available raw vectors and tabulate module errors with fixed denominators."""
    torch.set_num_threads(2)
    setup = json.loads((out / "setup.json").read_text())
    named = [(k, torch.empty(shape, device="meta")) for k, shape in setup["params"]]
    expected = ["_".join(t) for t in diag.schedule()]
    ready = [k for k in expected if (out / (k + ".json")).exists()]
    if (out / "summary.json").exists():
        summary = json.loads((out / "summary.json").read_text())
        if (
            ready[:16] != expected[:16]
            or ready[: len(summary["completed"])] != summary["completed"]
        ):
            raise ValueError("incomplete or unordered bank")
    results = {}

    def compare(x: str, y: str) -> None:
        if x in ready and y in ready:
            results[x + "__vs__" + y] = diag.cpu.compare(
                diag.load(out / (x + ".json")), diag.load(out / (y + ".json")), named
            )

    for k in ready:
        dtype, arm, mode = k.split("_")
        v = diag.load(out / (k + ".json"))
        if (
            v.numel() != sum(t.numel() for _, t in named)
            or not v.isfinite().all()
            or not v.norm() > 0
        ):
            raise ValueError("invalid gradient")
        del v
        base = f"{dtype}_{arm}_"
        if dtype == "fp32":
            compare("bf16_" + arm + "_" + mode, k)
        if mode == "shadow":
            obs = json.loads((out / (k + ".json")).read_text())["observer"]
            prior = json.loads((out / (base + "combined.json")).read_text())
            if (
                not obs["handles"]
                or not all(obs["unchanged"].values())
                or not obs["before"] == obs["after"] == prior["sha256"]
            ):
                raise ValueError("observer contamination")
        for ref in {
            "legacy": ["direct"],
            "combined": ["direct"],
            "shadow": ["legacy", "direct2"],
            "direct2": ["direct"],
            "combined2": ["combined", "direct2"],
            "combined3": ["combined", "combined2", "direct"],
            "factor": ["combined", "direct"],
            "reverse": ["combined"],
            "decoder": ["combined"],
            "regroup": ["legacy", "decoder"],
            "head": ["decoder"],
        }.get(mode, []):
            compare(k, base + ref)
        if mode == "factor":
            compare(base + "legacy", k)
    destination.mkdir(exist_ok=False)
    diag.cpu.write_table(destination / "modules.csv", results)
    diag.tr.write(destination / "report.json", dict(available=ready, metrics=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report(args.bank, args.report)
