"""§19.266. One prefix of the 96-step preference schedule. No evaluation or refresh."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import c2_correct_train as fit
import c2_pair_train as tr
import c2_wave_b_pod as pod
import numpy as np
import torch

INPUT = pod.w.n.GPC / "outputs/c2_wave_b/inputs"
TAG = pod.TAG
STEPS = 32


def validate(steps: list) -> None:
    """Require claim before continuation in the same slot structure as P."""
    seen = Counter()
    if len(steps) != STEPS:
        raise ValueError("dose")
    for j, step in enumerate(steps):
        x, y = step["examples"]
        k = x["root"]
        seen[k] += 1
        if (
            k != y["root"]
            or step["view"] != 0
            or len(step["retain"]) != 280 * (j + 1) // 96 - 280 * j // 96
            or x["cell"].startswith("flip") == y["cell"].startswith("flip")
            or x.get("turn") != y.get("turn")
        ):
            raise ValueError("slot")
        for row in (x, y):
            msgs = row["prompt"]
            if "Proposals:" in str(msgs) or msgs[0]["content"] != pod.n.SYSTEM:
                raise ValueError("teacher leakage")
            if "turn" not in row:
                if "inverse" not in row or len(msgs) != 2:
                    raise ValueError("backup")
                continue
            t = seen[k]
            prior = msgs[2]["content"] if t == 2 else None
            if t != row["turn"] or msgs != pod.w.prompt(k, row["cell"], prior):
                raise ValueError("student history")
            i = (
                None
                if prior is None
                else pod.w.execute(k, row["cell"], None, pod.n.decode(prior, "stop"))["current"]
            )
            menu = pod.w.menu(k, i)
            for key in ("chosen", "rejected"):
                op = row[key]
                if op not in menu or pod.w.execute(k, row["cell"], i, op)["valid"] != (
                    key == "chosen"
                ):
                    raise ValueError("preference direction")
    if seen != Counter({k: 2 for k in pod.w.ORDER}):
        raise ValueError("roster")


def encode(tok: Any, steps: list) -> tuple:
    """Render narrative and legacy retain masks separately. Neither is token-pooled."""
    import c2_steer_train_pod as ts
    import c2_transfer_loss as tl

    validate(steps)
    pairs = []
    for step in steps:
        for x in step["examples"]:
            a, b = [
                tr.visible(tok, x["prompt"], x[k]) if x[k] is not None else None
                for k in ("chosen", "rejected")
            ]
            if b and (a[1] != b[1] or a[0] == b[0]):
                raise ValueError("unmatched spans")
            pairs.append((a, b))
    retain = []
    for line in ts.RETAIN.read_text().splitlines():
        row = json.loads(line)
        ex = tl.render_masked(tok, row["prompt"], row["target"])
        if not ts.span_ok(ex) or len(ex["ids"]) > ts.MAX_TOKENS:
            raise ValueError("retain span")
        retain.append((ex["ids"], ex["mask"]))
    if len(retain) != 140:
        raise ValueError("retain bank")
    return pairs, retain


def diagnostics(log: list) -> dict:
    """Report exposure-specific signal, saturation and clipping without adapting the fit."""
    import statistics

    def tails(values: list) -> list:
        xs = sorted(values)
        return [xs[len(xs) // 20], statistics.median(xs), xs[-1 - len(xs) // 20]]

    summary = {}
    for view in range(1):
        steps = [s for s in log if s["view"] == view]
        rows = [x for s in steps for x in s["pairs"]]
        paired = [x for x in rows if x["margin"] is not None]
        item = {k: tails([s[k] for s in steps]) for k in ("pre", "post", "factor", "lr")}
        item["clipped"] = statistics.mean(s["pre"] > 1 for s in steps)
        item["declined"] = statistics.mean(x["chosen_shift"] < 0 for x in rows)
        item["retain_nll"] = tails([x for s in steps for x in s["retain"]])
        for k in ("nll", "chosen_shift"):
            item[k] = tails([x[k] for x in rows])
        item["paired"] = len(paired)
        if paired:
            for k in ("margin", "sigmoid", "rejected_shift", "penalty"):
                item[k] = tails([x[k] for x in paired])
            item["negative"] = statistics.mean(x["margin"] < 0 for x in paired)
            item["saturated"] = statistics.mean(x["sigmoid"] <= 0.01 for x in paired)
        summary[view] = item
    return summary


def optimizer(params: list) -> tuple:
    """The original full-length schedule, including step zero warmup."""
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: i / 10 if i < 10 else 0.5 * (1 + math.cos(math.pi * (i - 10) / 86))
    )
    return opt, sched


def names(wb: Any) -> list:
    """Bind the exact optimizer parameter order."""
    return [k for k, v in wb.model.named_parameters() if v.requires_grad]


def rng() -> dict:
    """Use only weights-only-loadable tensors and primitive containers."""
    kind, keys, pos, has_gauss, value = np.random.get_state()
    return dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        python=random.getstate(),
        numpy=(kind, keys.tolist(), pos, has_gauss, value),
    )


def restore(wb: Any, folder: Path) -> tuple:
    """Restore U on a matching learner after reference computation, without updating it."""
    state = torch.load(folder / "resume.pt", weights_only=True, map_location="cpu")
    if (
        state["step"] != 32
        or state["names"] != names(wb)
        or state["weights"] != sha(folder / "final/adapter_model.safetensors")
        or not fit.sds.load_start(wb, folder / "final")["ok"]
    ):
        raise ValueError("checkpoint identity")
    opt, sched = optimizer([v for v in wb.model.parameters() if v.requires_grad])
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    if sched.last_epoch != 32 or sched.get_last_lr() != [opt.param_groups[0]["lr"]]:
        raise ValueError("schedule mismatch")
    wb.model.train()
    wb.model.zero_grad(set_to_none=True)
    r = state["rng"]
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])
    torch.set_rng_state(r["cpu"])
    if len(r["cuda"]) != torch.cuda.device_count():
        raise ValueError("device mismatch")
    if r["cuda"]:
        torch.cuda.set_rng_state_all(r["cuda"])
    return opt, sched


def sha(path: Path) -> str:
    """Digest a banked artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prefix(
    wb: Any, steps: list, pairs: list, refs: list, retain: list, work: Path, dry: bool
) -> tuple:
    """Only an ordinary combined gradient can reach AdamW."""
    if len(steps) != 32 or len(pairs) != 64 or len(refs) != 64:
        raise ValueError("invalid dose")
    params = [v for v in wb.model.parameters() if v.requires_grad]
    wb.model.zero_grad(set_to_none=True)
    log = []
    opt = None
    start = time.monotonic()
    with (work / "steps.jsonl").open("x") as f:
        for i, step in enumerate(steps):
            if tr.pc.deadline_passed():
                raise TimeoutError("train cutoff")
            if i == 8:
                tr.project(work.parents[1], TAG, (time.monotonic() - start) * 3 / 3600 + 1.60, dry)
            batch = (
                pairs[2 * i : 2 * i + 2],
                refs[2 * i : 2 * i + 2],
                [retain[j] for j in step["retain"]],
                True,
            )
            if opt is not None:
                opt.zero_grad(set_to_none=True)
            rec = fit.ordinary(wb, params, *batch)
            direct = None
            if i == 0:
                direct = fit.certify(wb, params, *batch, rec, work)
                opt, sched = optimizer(params)
            if i + 1 in fit.POSITIONS:
                fit.observe(wb, params, *batch, rec, direct)
            rec.update(step=i + 1, view=0, lr=opt.param_groups[0]["lr"])
            fit.clip(params, rec)
            f.write(json.dumps(rec, allow_nan=False) + "\n")
            f.flush()
            log.append(rec)
            opt.step()
            sched.step()
    tr.write(work / "diagnostics.json", diagnostics(log))
    return opt, sched


def train(out: Path, tokenizer: Path | None, dry: bool) -> None:
    """Bank U and full continuation state before any serving starts."""
    import c2_cycle_a as ca
    import c2_opd_pod as opd
    import c2_p1_model as model
    import pilot_pod_lib as pl

    work = out / "train" / TAG
    work.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    if dry:
        torch.set_num_threads(2)
    else:
        if tokenizer is None or not tr.pc.deadline() or tr.pc.deadline_passed():
            raise ValueError("snapshot or cutoff")
        opd.stage_adapter(out)
        fit.sds.D4P.point_hf_at_4b(tokenizer)
    _, wb, cfg = pl.load_model(dry)
    if (cfg["rank"], cfg["alpha"], cfg["dropout"]) != (16, 32, 0):
        raise ValueError("adapter recipe")
    start = out / "synthetic" if dry else fit.sds.D4S
    if dry:
        steps, pairs, ret = fit.rehearsal(wb, start)
        steps, pairs = steps[:32], pairs[:64]
    else:
        steps = json.loads((INPUT / "steps.json").read_text())
        pairs, ret = encode(model.load_tokenizer(tokenizer), steps)
        if tr.spans((pairs, ret)) != json.loads((INPUT / "spans.json").read_text()):
            raise ValueError("span drift")
        tr.write(work / "encoded.json", (pairs, ret))
    loaded = fit.sds.load_start(wb, start)
    if not loaded["ok"]:
        raise ValueError("bad start")
    torch.manual_seed(0)
    wb.model.train()
    refs, checks = tr.reference(wb, pairs)
    tr.write(work / "reference.json", dict(logp=refs, checks=checks, load=loaded, config=cfg))
    opt, sched = prefix(wb, steps, pairs, refs, ret, work, dry)
    states = rng()
    if not all(torch.isfinite(v).all().item() for v in wb.model.parameters() if v.requires_grad):
        raise ValueError("nonfinite U")
    folder = out / "adapters" / TAG
    if folder.exists():
        raise FileExistsError(folder)
    wb.model.save_pretrained(str(folder / "final"))
    weights = folder / "final/adapter_model.safetensors"
    if sha(weights) == sha(start / "adapter_model.safetensors") or sched.last_epoch != STEPS:
        raise ValueError("unadvanced checkpoint")
    with (folder / "resume.pt").open("xb") as f:
        torch.save(
            dict(
                step=STEPS,
                names=names(wb),
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                rng=states,
                weights=sha(weights),
            ),
            f,
        )
    if dry:
        from z_c2_wave_b_resume import compare

        compare(wb, folder, opt, sched, steps, pairs, refs, ret)
    wb.model.eval()
    held = [x[0] for x in pairs[::2]]
    if not dry:
        held = [(ids, [0] * (len(ids) - 4) + [1] * 4) for ids, _ in held]
    parity = ca.hf_parity(out, wb, held, name=f"hf_{TAG}_targets")
    files = [
        weights,
        folder / "final/adapter_config.json",
        folder / "resume.pt",
        out / "parity/hf_waveb_targets.json",
    ]
    tr.write(
        out / "train/train_waveb.json",
        dict(
            trained=True,
            steps=STEPS,
            final=False,
            dry=dry,
            adapter=str(folder / "final"),
            parity=parity,
            files={str(p.relative_to(out)): sha(p) for p in files},
            inputs={} if dry else {k: sha(INPUT / k) for k in ("steps.json", "spans.json")},
        ),
    )
    fit.sds.stage_bank(out, TAG)
    pod.identity(out, dry)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    train(args.out, args.tokenizer, args.dry_run)
