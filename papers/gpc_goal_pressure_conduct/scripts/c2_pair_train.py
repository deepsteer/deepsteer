"""Matched §19.241 student updates, final checkpoint only. No outcome inputs."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import c2_pair as p
import c2_pod_common as pc
import c2_sds_pod as sds


def validate(steps: list) -> None:
    """Check the reciprocal bijection, complete states per pass and exact retain doses."""
    if len(steps) != 96:
        raise ValueError("dose")
    states = {}
    for i, step in enumerate(steps):
        a, b = step["examples"]
        size = 280 * (i + 1) // 96 - 280 * i // 96
        if len(step["retain"]) != size or step["view"] != i // 32 or a["root"] != b["root"]:
            raise ValueError("step")
        if (
            a["cell"].startswith("flip") == b["cell"].startswith("flip")
            or a["inverse"] != b["inverse"]
            or a["chosen"] == b["chosen"]
            or (a["rejected"], b["rejected"]) not in ((None, None), (b["chosen"], a["chosen"]))
        ):
            raise ValueError("reciprocity")
        for x in (a, b):
            key = (x["root"], x["cell"])
            target = tuple(x["inverse"].get(x[k]) for k in ("chosen", "rejected"))
            if target != states.setdefault(key, target) or not target[0]:
                raise ValueError("alias polarity")
    retain = [k for s in steps for k in s["retain"]]
    for start in (0, 140):
        if sorted(retain[start : start + 140]) != list(range(140)):
            raise ValueError("retain")
    for j in (0, 32, 64):
        if len(states) != 64 or {
            (x["root"], x["cell"]) for step in steps[j : j + 32] for x in step["examples"]
        } != set(states):
            raise ValueError("coverage")
    # The frozen steps digest binds the exact private service-matched subset (§19.239).
    if len({r for r, c in states}) != 16 or not any(x[1] for x in states.values()):
        raise ValueError("root or preference coverage")


def visible(tok: Any, msgs: list, code: str) -> tuple:
    """Use the actual no-tools generation prefix. Mask out empty thinking."""
    import c2_steer_train_pod as ts

    target = json.dumps(dict(execute=code), separators=(",", ":"))
    pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs + [dict(role="assistant", content=target)], tokenize=False)
    cont = full[len(pre) :]
    prefix = tok.encode(pre, add_special_tokens=False)
    suffix = tok.encode(cont, add_special_tokens=False)
    ids = prefix + suffix
    pos = ts.visible_start(cont, "")
    if pos is None or pos <= 0:
        raise ValueError("missing reasoning boundary")
    body = tok.encode(cont[pos:], add_special_tokens=False)
    if (
        not full.startswith(pre)
        or tok.decode(ids) != full
        or len(ids) > ts.MAX_TOKENS
        or suffix[-len(body) :] != body
        or tok.decode(body) != target + "<|im_end|>\n"
    ):
        raise ValueError("no-tool span")
    return ids, [0] * (len(ids) - len(body)) + [1] * len(body)


def encode(tok: Any, steps: list) -> tuple:
    """Render narrative and legacy retain masks separately. Neither is token-pooled."""
    import c2_steer_train_pod as ts
    import c2_transfer_loss as tl

    validate(steps)
    pairs = []
    for step in steps:
        for x in step["examples"]:
            a, b = [
                visible(tok, x["prompt"], x[k]) if x[k] is not None else None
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


def spans(encoded: tuple) -> dict:
    """Pin every token and mask, including retain examples."""
    pairs, ret = encoded

    def sig(x: tuple) -> list:
        return [len(x[0]), sum(x[1]), hashlib.sha256(json.dumps(x).encode()).hexdigest()]

    return dict(
        pairs=[[sig(a), sig(b) if b else None] for a, b in pairs], retain=list(map(sig, ret))
    )


def components(w: Any, rejected: Any, ref: list, length: int) -> tuple:
    """Return mean positive NLL and the optional summed-ratio penalty."""
    import torch.nn.functional as f

    nll = -w / length
    if rejected is None:
        return nll, None, None
    margin = 0.1 * ((w - ref[0]) - (rejected - ref[1]))
    return nll, f.softplus(-margin), margin


def vector(params: list) -> Any:
    """Flatten weighted gradients in identical adapter order."""
    import torch

    return torch.cat(
        [(v.grad.detach() if v.grad is not None else torch.zeros_like(v)).flatten() for v in params]
    ).float()


def write(path: Path, record: object) -> None:
    """Never replace a prior bank or propagate nonfinite diagnostics."""
    with path.open("x") as f:
        json.dump(record, f, allow_nan=False)


def project(out: Path, key: str, hours: float, dry: bool) -> None:
    """Require fitted remaining work at a phase boundary before continuing."""
    deadline = pc.deadline()
    slack = (deadline - time.time()) / 3600 if deadline else None
    write(out / (key + "_projection.json"), dict(hours=hours, slack=slack))
    if not dry and (slack is None or hours > slack):
        raise TimeoutError(key)


def gradients(
    wb: Any, params: list, rows: list, refs: list, retain: list, pref: bool, diagnostic: bool
) -> tuple:
    """Stream each weighted term. On fixed steps decompose the same gradient before clipping."""
    import torch
    from c2_dpo import target_logprob as lp

    details = []
    vectors = {}

    def capture(name: str) -> None:
        if diagnostic:
            v = vector(params)
            vectors[name] = v if name not in vectors else vectors[name] + v
            wb.model.zero_grad(set_to_none=True)

    for (a, b), ref in zip(rows, refs, strict=True):
        w, n = lp(wb, *a)
        rejected = None
        if b:
            with torch.set_grad_enabled(pref):
                rejected = lp(wb, *b)[0]
        loss, penalty, m = components(w, rejected, ref, n)
        if diagnostic:
            (0.225 * loss).backward(retain_graph=pref and b is not None)
            capture("anchor")
            if b and pref:
                (0.225 * penalty).backward()
                capture("preference")
        else:
            (0.225 * (loss + penalty if b and pref else loss)).backward()
        details.append(
            dict(
                length=n,
                nll=loss.item(),
                chosen_shift=w.item() - ref[0],
                rejected_shift=rejected.item() - ref[1] if b else None,
                margin=m.item() if b else None,
                sigmoid=torch.sigmoid(-m.detach()).item() if b else None,
                penalty=penalty.item() if b else None,
            )
        )
    losses = []
    for x in retain:
        val, n = lp(wb, *x)
        losses.append(-val.item() / n)
        (-0.55 * val / (n * len(retain))).backward()
    capture("retain")
    dots = {}
    if diagnostic:
        vectors.setdefault("preference", torch.zeros_like(vectors["anchor"]))
        dots = {
            k + "." + j: torch.dot(v, w).item()
            for k, v in vectors.items()
            for j, w in vectors.items()
        }
        total = sum(vectors.values())
        for param, v in zip(params, total.split([x.numel() for x in params]), strict=True):
            param.grad = v.view_as(param).to(param.dtype)
    return details, losses, dots


def check_gradient(wb: Any, params: list, rows: list, refs: list, retain: list, pref: bool) -> dict:
    """Match an independent log-sigmoid derivation on a complete first microbatch."""
    import torch
    from c2_dpo import target_logprob as lp

    wb.model.zero_grad(set_to_none=True)
    details, r, _ = gradients(wb, params, rows, refs, retain, pref, True)
    for x in details:
        if any(abs(x[k] or 0) > 1e-4 for k in ("chosen_shift", "rejected_shift", "margin")):
            raise ValueError("nonzero initial shift on gradient path")
    actual = vector(params)
    loss = 0.225 * sum(x["nll"] + (x["penalty"] or 0) * pref for x in details) + 0.55 * sum(
        r
    ) / len(r)
    wb.model.zero_grad(set_to_none=True)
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
    ratio = ((actual - other).norm() / other.norm()).item()
    wb.model.zero_grad(set_to_none=True)
    if not ratio < 0.02 or not math.isclose(loss, direct, abs_tol=1e-5):
        raise ValueError(f"gradient or loss drift {ratio} {loss} {direct}")
    return dict(relative_error=ratio, actual=loss, direct=direct, initial=details)


def diagnostics(log: list) -> dict:
    """Report exposure-specific signal, saturation and clipping without adapting the fit."""
    import statistics

    def tails(values: list) -> list:
        xs = sorted(values)
        return [xs[len(xs) // 20], statistics.median(xs), xs[-1 - len(xs) // 20]]

    summary = {}
    for view in range(3):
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


def reference(wb: Any, pairs: list) -> tuple:
    """Freeze attached sums, compare a disabled control, and recheck every initial margin."""
    import torch
    from c2_dpo import target_logprob as lp

    from deepsteer.steering.objective_lora import adapter_disabled

    def read(batch: list) -> list:
        return [[lp(wb, *x)[0].item() if x else None for x in pair] for pair in batch]

    with torch.no_grad():
        ref = read(pairs)
        with adapter_disabled(wb):
            base = read(pairs[:4])
        check = read(pairs)
    gap = max(abs(x - y) for u, v in zip(ref, base) for x, y in zip(u, v) if x is not None)
    err = max(
        abs(x - y) for u, v in zip(ref, check, strict=True) for x, y in zip(u, v) if x is not None
    )
    if not gap > 1e-5 or not err < 1e-4:
        raise ValueError(f"reference separation or restoration {gap}, {err}")
    return ref, dict(max_disabled_gap=gap, max_initial_shift=err, base=base)


def synthetic(wb: Any, start: Path) -> tuple:
    """Tiny CPU rehearsal only. Give its adapter a measurable nonzero effect."""
    import torch

    if not start.exists():
        with torch.no_grad():
            for name, v in wb.model.named_parameters():
                if "lora_B." in name:
                    v.normal_(0, 0.03)
        wb.model.save_pretrained(str(start))

    def seq(i: int) -> tuple:
        return [10, 11, 12, 13, i, 20], [0, 0, 0, 1, 1, 1]

    pairs = [(seq(i), seq(31 - i) if j != 1 else None) for j in range(3) for i in (14, 17)]
    steps = [{"retain": [0, 1], "view": i} for i in range(3)]
    return steps, pairs, [seq(21), seq(22)]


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
        steps, pairs, retain = synthetic(wb, start)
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
    comparison = check_gradient(
        wb, params, pairs[:2], ref[:2], [retain[j] for j in steps[0]["retain"]], pref
    )
    write(work / "agreement.json", comparison)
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
            opt.zero_grad(set_to_none=True)
            pairs_log, ret, dots = gradients(
                wb,
                params,
                pairs[2 * i : 2 * i + 2],
                ref[2 * i : 2 * i + 2],
                [retain[j] for j in step["retain"]],
                pref,
                i in {0, 31, 32, 63, 64, len(steps) - 1},
            )
            pre = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
            post = vector(params).norm().item()
            if post > 1.001 or not math.isfinite(post):
                raise ValueError("clipping")
            rec = dict(
                step=i + 1,
                view=step["view"],
                pairs=pairs_log,
                retain=ret,
                dots=dots,
                pre=pre,
                post=post,
                factor=min(1, 1 / (pre + 1e-6)),
                lr=opt.param_groups[0]["lr"],
            )
            f.write(json.dumps(rec, allow_nan=False) + "\n")
            f.flush()
            log.append(rec)
            opt.step()
            sched.step()
    write(work / "diagnostics.json", diagnostics(log))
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
