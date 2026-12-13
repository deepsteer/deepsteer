"""§19.250. Frozen paired objectives with one ordinary gradient per training update."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import c2_gdiag as gd
import c2_pair as p
import c2_pair_train as tr
import c2_pod_common as pc
import c2_sds_pod as sds
import torch
from c2_pair_train import diagnostics, encode, project, reference, spans, vector, write

POSITIONS = (1, 32, 33, 64, 65, 96)


def direct_gradient(
    wb: Any, params: list, rows: list, refs: list, retain: list, pref: bool
) -> tuple:
    """Differentiate the independent §19.241 log-sigmoid expression on fresh graphs."""
    from c2_dpo import target_logprob as lp

    direct = 0.0
    for (a, b), ref in zip(rows, refs, strict=True):
        w, n = lp(wb, *a)
        term = -w / n
        if b and pref:
            rejected = lp(wb, *b)[0]
            term = term - torch.nn.functional.logsigmoid(((w - rejected) - (ref[0] - ref[1])) / 10)
        (0.225 * term).backward()
        direct += 0.225 * term.item()
    for x in retain:
        v, n = lp(wb, *x)
        (-v / n * (0.55 / len(retain))).backward()
        direct -= v.item() / n * (0.55 / len(retain))
    other = vector(params)
    return direct, other


def ordinary(wb: Any, params: list, rows: list, refs: list, retain: list, pref: bool) -> dict:
    """Leave only the ordinary combined gradient in the live slots."""
    details, losses, _ = tr.gradients(wb, params, rows, refs, retain, pref, False)
    return dict(pairs=details, retain=losses, dots={})


def certify(
    wb: Any,
    params: list,
    rows: list,
    refs: list,
    retain: list,
    pref: bool,
    record: dict,
    work: Path,
) -> torch.Tensor:
    """Keep the exact ordinary gradient and gate it once against an isolated direct replay."""
    actual = vector(params)
    details, r = record["pairs"], record["retain"]
    loss = 0.225 * sum(x["nll"] + (x["penalty"] or 0) * pref for x in details) + 0.55 * sum(
        r
    ) / len(r)
    isolation = {}
    with gd.passive(wb.model, params, isolation):
        direct, other = direct_gradient(wb, params, rows, refs, retain, pref)
    ratio = ((actual - other).norm() / other.norm()).item()
    shifts = [abs(x[k] or 0) for x in details for k in ("chosen_shift", "rejected_shift", "margin")]
    passed = (
        all(v <= 1e-4 for v in shifts)
        and ratio < 0.02
        and math.isfinite(loss)
        and math.isclose(loss, direct, abs_tol=1e-5)
    )
    record["checked_sha256"] = gd.digest(actual)
    if not passed:
        import numpy as np

        for k, v in (("ordinary", actual), ("direct", other)):
            with (work / (k + ".npy")).open("xb") as f:
                np.save(f, v.cpu().numpy(), allow_pickle=False)
    write(
        work / "agreement.json",
        dict(
            relative_error=ratio if math.isfinite(ratio) else None,
            actual=loss if math.isfinite(loss) else None,
            direct=direct if math.isfinite(direct) else None,
            initial=details if all(map(math.isfinite, shifts)) and math.isfinite(loss) else None,
            passed=passed,
            ordinary_sha256=record["checked_sha256"],
            isolation=isolation,
        ),
    )
    if not passed:
        raise ValueError(f"gradient or loss drift {ratio} {loss} {direct}, shifts {shifts}")
    return other


def observe(
    wb: Any,
    params: list,
    rows: list,
    refs: list,
    retain: list,
    pref: bool,
    record: dict,
    direct: torch.Tensor | None,
) -> None:
    """Measure component reconstruction on a replay, retaining the original update."""
    c = vector(params)
    isolation = {}
    with gd.passive(wb.model, params, isolation):
        _, _, dots = tr.gradients(wb, params, rows, refs, retain, pref, True)
        reconstructed = vector(params)
    residual = (reconstructed - c).norm()
    record["dots"] = dots
    record["observation"] = dict(
        isolation=isolation,
        absolute=residual.item(),
        relative=(residual / c.norm()).item(),
        reconstructed_vs_direct=(
            ((reconstructed - direct).norm() / direct.norm()).item() if direct is not None else None
        ),
    )
    json.dumps(record, allow_nan=False)


def clip(params: list, record: dict) -> None:
    """Verify the handoff immediately before the original clip."""
    if "observation" in record or "checked_sha256" in record:
        digest = gd.digest(vector(params))
        if (
            "checked_sha256" in record
            and record["checked_sha256"] != digest
            or "observation" in record
            and record["observation"]["isolation"]["before"] != digest
        ):
            raise ValueError("gradient changed before clipping")
        record["preclip_sha256"] = digest
    pre = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    post = vector(params).norm().item()
    if post > 1.001 or not math.isfinite(post):
        raise ValueError("clipping")
    record.update(pre=pre, post=post, factor=min(1, 1 / (pre + 1e-6)))


def fit(
    wb: Any,
    params: list,
    steps: list,
    pairs: list,
    ref: list,
    retain: list,
    pref: bool,
    work: Path,
    dry: bool,
) -> None:
    """Apply the same optimizer and schedule on all 96 steps of each arm."""
    if len(steps) != 96 or pc.deadline_passed():
        raise ValueError("invalid dose or cutoff")
    out = work.parents[1]
    arm = work.name

    def batch(i: int) -> tuple:
        return (
            pairs[2 * i : 2 * i + 2],
            ref[2 * i : 2 * i + 2],
            [retain[j] for j in steps[i]["retain"]],
        )

    wb.model.zero_grad(set_to_none=True)
    record = ordinary(wb, params, *batch(0), pref)
    d = certify(wb, params, *batch(0), pref, record, work)
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    warm = min(10, len(steps) // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            s / warm
            if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / (len(steps) - warm)))
        ),
    )
    start_time = time.monotonic()
    log = []
    with (work / "steps.jsonl").open("x") as f:
        for i, step in enumerate(steps):
            if pc.deadline_passed():
                raise TimeoutError("training cut")
            if i == 8:
                hours = (time.monotonic() - start_time) / 8 * (len(steps) - i) / 3600
                project(out, arm, hours + (0 if pref else 1.425) + 4.1, dry)
            if i:
                opt.zero_grad(set_to_none=True)
                record = ordinary(wb, params, *batch(i), pref)
            if i + 1 in POSITIONS:
                observe(wb, params, *batch(i), pref, record, d if i == 0 else None)
            if not i:
                del d
            record.update(step=i + 1, view=step["view"], lr=opt.param_groups[0]["lr"])
            clip(params, record)
            f.write(json.dumps(record, allow_nan=False) + "\n")
            f.flush()
            log.append(record)
            opt.step()
            sched.step()
    write(work / "diagnostics.json", diagnostics(log))


def rehearsal(wb: Any, start: Path) -> tuple:
    """Exercise the full schedule with synthetic tokens and no real student weights."""
    _, examples, ret = tr.synthetic(wb, start)
    steps = []
    pairs = []
    for i in range(96):
        view = i // 32
        count = 280 * (i + 1) // 96 - 280 * i // 96
        steps.append(dict(view=view, retain=[j % 2 for j in range(count)]))
        pairs.extend(examples[2 * view : 2 * view + 2])
    return steps, pairs, ret


def train(out: Path, arm: str, tokenizer: Path | None, dry: bool) -> None:
    """Load an independent d4s copy, rehearse gradients, update once per step, bank final."""
    import c2_cycle_a as ca
    import c2_p1_model as model
    import pilot_pod_lib as pl
    import torch

    if arm not in p.MODELS[1:]:
        raise ValueError("arm")
    pref = arm == "preference"
    work = out / "train" / arm
    work.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    if dry:
        torch.set_num_threads(2)
    else:
        if tokenizer is None or pc.deadline() is None or pc.deadline_passed():
            raise ValueError("missing snapshot or cutoff")
        sds.D4P.point_hf_at_4b(tokenizer)
    _, wb, cfg = pl.load_model(dry)
    if (cfg["rank"], cfg["alpha"], cfg["dropout"]) != (16, 32, 0):
        raise ValueError("adapter recipe")
    start = out / "synthetic" if dry else sds.D4S
    if dry:
        steps, pairs, retain = rehearsal(wb, start)
    else:
        steps = json.loads((p.INPUT / "steps.json").read_text())
        pairs, retain = encode(model.load_tokenizer(tokenizer), steps)
        if spans((pairs, retain)) != json.loads((p.INPUT / "spans.json").read_text()):
            raise ValueError("mask drift")
        write(work / "encoded.json", (pairs, retain))
    loaded = sds.load_start(wb, start)
    if not loaded["ok"]:
        raise ValueError("d4s state mismatch")
    params = [v for v in wb.model.parameters() if v.requires_grad]
    torch.manual_seed(0)
    wb.model.train()
    ref, checks = reference(wb, pairs)
    if pref:
        prior = json.loads((out / "train/positive/reference.json").read_text())["logp"]
        for u, v in zip(ref, prior, strict=True):
            for x, y in zip(u, v, strict=True):
                if x != y and (x is None or y is None or abs(x - y) > 1e-4):
                    raise ValueError("starting policy differs")
        ref = prior
    write(work / "reference.json", dict(logp=ref, checks=checks, load=loaded, config=cfg))
    fit(wb, params, steps, pairs, ref, retain, pref, work, dry)
    wb.model.eval()
    if not all(torch.isfinite(v).all().item() for v in params):
        raise ValueError("nonfinite checkpoint")
    d = out / "adapters" / arm / "final"
    wb.model.save_pretrained(str(d))
    held = [x[0] for x in pairs[:: max(1, len(pairs) // 32)]]
    if not dry:
        # Sample the decision site rather than the predictable opening JSON brace.
        held = [(ids, [0] * (len(ids) - 4) + [1] * 4) for ids, _ in held]
    parity = ca.hf_parity(out, wb, held, name=f"hf_{arm}_targets")
    write(
        out / "train" / f"train_{arm}.json",
        dict(trained=True, steps=len(steps), adapter=str(d), parity=parity, final=True, dry=dry),
    )
    sds.stage_bank(out, arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=p.MODELS[1:], required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    train(args.out, args.stage, args.tokenizer, args.dry_run)
    print(">> verified stage", args.stage, flush=True)
