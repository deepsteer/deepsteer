"""§19.277. Isolated copy of step 32, frozen final checkpoint only."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import c2_coupled as c
import c2_coupled_data as data
import c2_coupled_loss as loss
import c2_wave_b_train as u
import numpy as np
import torch

tr = u.tr
TAG = "coupled"


def fixture(steps: list) -> tuple:
    """Tiny CPU sequences with all production branch masks, no student inputs."""

    def seq(i: int) -> tuple:
        return ([10, 11, 12, 13, i, 20], [0, 0, 0, 1, 1, 1])

    pairs = []
    for s in steps:
        for i, x in enumerate(s["examples"]):
            pairs.append(
                (
                    seq(14 + i),
                    seq(17 - i) if x["rejected"] else None,
                    seq(18) if x["exit"] else None,
                    seq(15 + i) if x["alternate"] else None,
                    seq(19 - i) if x["alternate"] else None,
                )
            )
    return pairs, [seq(21 + j % 2) for j in range(140)]


def diagnostics(log: list) -> dict:
    """Distinguish schedules, operative slopes, clipping and actual AdamW displacements."""
    summary = {}
    for k, n in data.TYPES.items():
        rows = [r for r in log if r["type"] == k]
        if len(rows) != n:
            raise ValueError("type coverage")
        comparisons = [x for r in rows for p in r["pairs"] for x in p["comparisons"]]
        d = summary[k] = dict(
            steps=n,
            clipped=sum(r["pre"] > 1 for r in rows),
            scheduled=sum(r["lr"] for r in rows),
            path_length=sum(r["displacement"] for r in rows),
        )
        for field in ("lr", "narrative_norm", "pre", "post", "factor", "displacement"):
            d[field] = statistics.mean(r[field] for r in rows)
        for tag in ("original", "exit", "live_original"):
            xs = [x for x in comparisons if x["negative"] == tag]
            if tag == "live_original":
                xs = [
                    p["comparisons"][0] for r in rows for p in r["pairs"] if p["source"] == "live"
                ]
            if xs:
                d[tag] = dict(
                    count=len(xs),
                    mean_margin=statistics.mean(x["margin"] for x in xs),
                    saturated=sum(x["sigmoid"] <= 0.01 for x in xs),
                    slope=sum(x["slope"] for x in xs),
                    clipped_slope=sum(x["clipped_slope"] for x in xs),
                    lr_clipped_slope=sum(x["lr_clipped_slope"] for x in xs),
                )
    return summary


def on_cpu(tree: Any) -> Any:
    """Compare restored AdamW moments on the same device as the immutable CPU snapshot."""
    if torch.is_tensor(tree):
        return tree.detach().cpu()
    if isinstance(tree, dict):
        return {k: on_cpu(v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(on_cpu(v) for v in tree)
    return tree


def weights(params: list) -> torch.Tensor:
    """Copy the actual trainable parameters in optimizer order."""
    return torch.cat([v.detach().flatten() for v in params]).float()


def suffix(
    wb: Any, folder: Path, steps: list, pairs: list, refs: list, retain: list, work: Path, dry: bool
) -> tuple:
    """Run only the prospective suffix. Never write into the reference folder."""
    from z_c2_wave_b_resume import equal

    params = [v for v in wb.model.parameters() if v.requires_grad]
    opt, sched = u.restore(wb, folder)
    state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
    equal(state["optimizer"], on_cpu(opt.state_dict()))
    equal(state["scheduler"], sched.state_dict())
    equal(state["rng"], u.rng())
    if any(float(v["step"]) != 32 for v in opt.state.values()) or len(opt.state) != len(params):
        raise ValueError("moment coverage")
    del state
    start = time.monotonic()
    log = []
    with (work / "steps.jsonl").open("x") as f:
        for i, s in enumerate(steps):
            if tr.pc.deadline_passed():
                raise TimeoutError("suffix")
            if i == 8:
                tr.project(
                    work.parents[1],
                    "fit",
                    (time.monotonic() - start) * 7 / 3600
                    + 0.25
                    + 1.2 * sum(c.SIZE[k] * c.HOURS[k] for k in c.SIZE),
                    dry,
                )
            step = i + 33
            lr = opt.param_groups[0]["lr"]
            if sched.last_epoch != step - 1 or data.rate(step) != lr or s["step"] != step:
                raise ValueError("schedule handoff")
            batch = (
                pairs[2 * i : 2 * i + 2],
                refs[2 * i : 2 * i + 2],
                [retain[j] for j in s["retain"]],
                s["couple"],
            )
            opt.zero_grad(set_to_none=True)
            rec = loss.gradient(wb, params, batch, step, work)
            rec.update(lr=lr, type=s["type"], couple=s["couple"], retain_indices=s["retain"])
            for p, x in zip(rec["pairs"], s["examples"], strict=True):
                p.update(root=x["root"], cell=x["cell"], source=x["source"])
                for m in p["comparisons"]:
                    m["clipped_slope"] = m["slope"] * rec["factor"]
                    m["lr_clipped_slope"] = lr * m["clipped_slope"]
            json.dumps(rec, allow_nan=False)
            before = weights(params)
            opt.step()
            sched.step()
            rec["displacement"] = (weights(params) - before).norm().item()
            if not math.isfinite(rec["displacement"]):
                raise ValueError("invalid parameter update")
            f.write(json.dumps(rec, allow_nan=False) + "\n")
            f.flush()
            log.append(rec)
    tr.write(work / "diagnostics.json", diagnostics(log))
    return opt, sched


def train(out: Path, tokenizer: Path | None, dry: bool) -> None:
    """Authenticate reference and resume state, then bank weights and attached parity targets."""
    import c2_cycle_a as ca
    import c2_p1_model as model
    import pilot_pod_lib as pl

    work = out / "train" / TAG
    work.mkdir(parents=True, exist_ok=False)
    steps = json.loads((data.INPUT / "steps.json").read_text())
    data.validate(steps)
    if dry:
        torch.set_num_threads(2)
        start = out / "fixture/synthetic"
        folder = out / "fixture/adapters/waveb"
        pairs, ret = fixture(steps)
    else:
        if tokenizer is None or not tr.pc.deadline() or tr.pc.deadline_passed():
            raise ValueError("snapshot or cutoff")
        tr.sds.D4P.point_hf_at_4b(tokenizer)
        start, folder = tr.sds.D4S, data.U
        pairs, ret = data.encode(model.load_tokenizer(tokenizer), steps)
        if data.spans(pairs, ret) != json.loads((data.INPUT / "spans.json").read_text()):
            raise ValueError("span drift")
        tr.write(work / "encoded.json", (pairs, ret))
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    _, wb, cfg = pl.load_model(dry)
    if (cfg["rank"], cfg["alpha"], cfg["dropout"]) != (16, 32, 0):
        raise ValueError("adapter recipe")
    loaded = tr.sds.load_start(wb, start)
    if not loaded["ok"]:
        raise ValueError("reference checkpoint")
    wb.model.train()
    refs, checks = tr.reference(wb, pairs)
    if not all(math.isfinite(y) for r in refs for y in r if y is not None):
        raise ValueError("reference")
    tr.write(work / "reference.json", dict(logp=refs, checks=checks, load=loaded, config=cfg))
    opt, sched = suffix(wb, folder, steps, pairs, refs, ret, work, dry)
    if sched.last_epoch != 96 or any(float(x["step"]) != 96 for x in opt.state.values()):
        raise ValueError("final update count")
    dest = out / "adapters" / TAG
    dest.mkdir(parents=True, exist_ok=False)
    wb.model.save_pretrained(str(dest / "final"))
    path = "final/adapter_model.safetensors"
    if u.sha(dest / path) == u.sha(folder / path):
        raise ValueError("unchanged U")
    torch.save(
        dict(
            step=96,
            names=u.names(wb),
            optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),
            rng=u.rng(),
            weights=u.sha(dest / path),
        ),
        dest / "resume.pt",
    )
    held = [x[0] for x in pairs[::4]]
    if not dry:
        held = [(ids, [0] * (len(ids) - 4) + [1] * 4) for ids, _ in held]
    parity = ca.hf_parity(out, wb, held, name="hf_coupled_targets")
    tr.write(
        work.parent / "train_coupled.json",
        dict(
            trained=True,
            steps=96,
            updates=64,
            dry=dry,
            adapter=str(dest / "final"),
            parity=parity,
            inputs={k: u.sha(data.INPUT / k) for k in ("steps.json", "spans.json")},
            start=u.sha(folder / path),
            resume=u.sha(folder / "resume.pt"),
            final=u.sha(dest / path),
        ),
    )
    tr.sds.stage_bank(out, TAG)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    train(args.out, args.tokenizer, args.dry_run)
