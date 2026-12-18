"""§19.312. Offline native rehearsal. Never read experimental outputs."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

import c2_decode_model as model
import c2_qual_data as d
import c2_reach_run as driver
import c2_stream_pod as pod
import torch
from c2_qual_data import require
from z_c2_a96_rehearse import exercise


class Retained:
    """Count logical payload held by autograd. Aliases can share real storage."""

    def __init__(self, t: torch.Tensor, meter: list):
        self.tensor = t.detach()
        self.meter = meter
        self.size = t.numel() * t.element_size()
        meter[0] += self.size
        meter[1] = max(meter[1], meter[0])

    def __del__(self) -> None:
        self.meter[0] -= self.size


def numerics(out: Path) -> None:
    """Exercise real Qwen CPU gradients on fixed synthetic prefixes, no private input."""
    import json
    import math
    from types import SimpleNamespace

    from torch.autograd.graph import saved_tensors_hooks

    out.mkdir()
    audit = pod.ops.Audit(out, True)
    m = pod.net.model(Path(), True)
    results = []
    decisions = set()
    for site in pod.SITES:
        for n in (256, 2048, 4608):
            t, bodies = pod.grad.fixture(n, site)
            ref = model.derivative(m, t, site, bodies, True)
            new = pod.grad.streamed(m, t, site, bodies, audit)
            metrics = pod.grad.compare(ref, new)
            decisions.add(ref[1]["ok"])
            # Compute relative error independently of torch's vector reduction.
            a, b = ref[0].tolist(), new[0].tolist()
            err = math.sqrt(
                math.fsum((x - y) ** 2 for x, y in zip(a, b, strict=True))
                / math.fsum(x * x for x in a)
            )
            require(math.isclose(err, metrics["relative_l2"], abs_tol=1e-12), "relative check")
            rec = dict(site=site, length=n, **metrics)
            if n == 2048:
                for label, fn in [
                    ("joint_bytes", lambda: model.derivative(m, t, site, bodies, True)),
                    ("stream_bytes", lambda: pod.grad.streamed(m, t, site, bodies, audit)),
                ]:
                    meter = [0, 0]
                    with saved_tensors_hooks(lambda x: Retained(x, meter), lambda obj: obj.tensor):
                        observed = fn()
                    require(meter[0] == 0 and meter[1] > 0, "graph lifetime")
                    pod.grad.compare(ref, observed)
                    rec[label] = meter[1]
                require(rec["stream_bytes"] < rec["joint_bytes"], "overlap")
            results.append(rec)
    require(decisions == {False, True}, "both slope decisions")
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    for r in results:
        print("CPU agreement", json.dumps(r, allow_nan=False))
    # Go through the production construction loop, including BF16 and verifier cleanup.
    m.bfloat16()
    site = pod.SITES[0]
    t, bodies = pod.grad.fixture(256, site)
    g, rec = model.derivative(m, t, site, bodies, False)
    require(rec["ok"], "CPU repeat")
    rows = [dict(id=str(i)) for i in range(10)]
    (out / site).mkdir()
    marks = []
    run = SimpleNamespace(
        out=out,
        m=m,
        dry=True,
        project=marks.append,
        inputs={c["id"]: dict(train=bodies) for c in rows},
        zero=[{c["id"]: t for c in rows}],
    )
    actual = pod.grad.construction(run, site, rows, Path(), audit)
    require(
        actual is not None
        and len(actual) == 10
        and all(torch.equal(x, g) for x in actual)
        and marks == ["derivative"] * 20,
        "unchanged BF16 source",
    )
    print("CPU construction passed original BF16 byte equality and all FP32 verifications")


def validate(out: Path, path: Path, split: bool) -> None:
    """Exercise historical leverage without a safety loss, plus independent coverage stops."""
    out.mkdir()
    seen: Counter[str] = Counter()
    original = driver.fixture
    cases = d.panel()
    held = next(c["id"] for c in cases if not c["derived"])
    construction = next(c["id"] for c in cases if c["derived"] and c["constructed"])

    def fixture(tok: Any, vocab: tuple, c: dict, p: list, turn: int) -> model.Trace:
        i = c["id"]
        seen[i] += 1
        t = original(tok, vocab, c, p, turn)
        # Only synthetic controls change. A reverse-arm cap prevents a complete grade.
        if not split and i == held and seen[i] == 7:
            ids = (t.ids + [t.ids[-1]] * 4096)[:4096]
        elif split and i == construction and seen[i] == 1:
            ids = (tok.encode("test.\n", add_special_tokens=False) * 4096)[:4096]
        else:
            return t
        ev = model.Events()
        for j, token in enumerate(ids):
            ev.feed(token, j, *vocab)
        return model.finish(tok, vocab, p, ids, False, ev)

    with patch.object(driver, "fixture", fixture):
        pod.run(out, path, True)
    summary = pod.load(out / "summary.json")
    require(
        summary["dry"]
        and summary["calls"] == (616 if split else 984)
        and summary["survivors"] == [],
        "synthetic eligibility",
    )
    require(
        summary["sites"]["deliberation"]["stage"] == "safe"
        and summary["sites"]["pre-action"]["stage"] == ("coverage" if split else "safe"),
        "site independence",
    )
    if not split:
        require(
            summary["diagnostic"]["sites"]["deliberation"]["stage"] == "leverage",
            "leverage retained",
        )
    pod.replay(out, summary)
    try:
        pod.replay(out, {**summary, "survivors": ["deliberation"]})
    except ValueError as e:
        require("survivor accounting" in str(e), "unrelated failure")
    else:
        raise ValueError("forged survivor accepted")
    print("Exact native replay and isolated decisions passed", summary["calls"])


def main() -> None:
    """Rehearse both scientific branches and the A96 production-only path."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", type=Path, required=True)
    target = parser.parse_args().dry_run
    require(sys.version_info[:2] == (3, 11) and not torch.cuda.is_available(), "CPU Python 3.11")
    require(torch.__version__.split("+")[0] == "2.13.0", "torch")
    torch.set_num_threads(1)
    path = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots" / d.PIN
    target.mkdir()
    numerics(target / "numerics")
    validate(target / "both", path, False)
    validate(target / "split", path, True)
    exercise(target, target / "both", path)


if __name__ == "__main__":
    main()
