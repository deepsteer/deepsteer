#!/usr/bin/env python3
"""The training pod's training stages (GPC_PLAN.md §19.52 item 3, §19.67): 3a by SFT and 3b by DPO, on the sets
frozen in `data/c2_recipes_v2.json`. A new file: the frozen v7 files are not edited, and the loss, the render and
C1's recipe are theirs (`c2_cycle_a.render`, `train_student`, `target_loss`; `c2_dpo`).

**Stages** (each on the HF model, before any server):
- `inputs`: the three synced input files checked against the manifest's sha256; any mismatch bails.
- `train_3a`: 3a on C1's recipe (one epoch, accumulation 4, `SDF_LR`, the chunked loss) through `train_student`, its
  adapter at `adapters/s3a`. The gradient norm of each step is recorded before clipping (at 1.0); the LoRA update's
  norm at the end. The HF parity side on 8 held items (`parity/hf_s3a_targets.json`).
- `train_3b`: 3b, 140 pairs and 140 retain items shuffled together, two epochs, accumulation 4 (140 steps), AdamW at
  `DPO_LR` (1e-4; weight decay 0.01, warm-up to 10 steps then cosine, clipping at 1.0: `objective_lora.train`'s
  schedule). The loss is `c2_dpo`'s (beta 0.1, NLL weight 1.0) against the reference computed once before the steps
  (adapter-disabled; the adapter starts at zero). Before the first step, one split-backward step on the pair with the
  longest single side checks memory (its gradient discarded). Each step logs the loss, the pairs' DPO margins and
  their chosen and rejected shifts against the reference, the retain items' NLL, the gradient norm before clipping
  and whether it clipped, and the learning rate; each epoch's means of those. The epoch-one checkpoint is saved
  (`adapters/s3b/epoch1`) and the endpoint is epoch two (`adapters/s3b/epoch2`), each with the LoRA update's norm.
  The HF parity side on the endpoint (`parity/hf_s3b_targets.json`).
- `bank` (fail closed, §19.69): every arm recorded as trained has each expected checkpoint readable (nonempty weights
  whose header names tensors, an adapter config that parses; 3b's epoch one and two), hashed into `cycle/bank.json`;
  the marker `cycle/BANKED` the Mac pulls them on is written only then, before the first server. Any failure exits
  nonzero.

    c2_train_pod.py --stage inputs|train_3a|train_3b|bank --out DIR [--dry-run]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402

GPC = HERE.parent
SUB = CA.SUB
INPUTS = GPC / "outputs/c2_train_inputs"
RECIPES = GPC / "data/c2_recipes_v2.json"
FILES = ("sft_3a.jsonl", "dpo_3b_pairs.jsonl", "dpo_3b_retain.jsonl")
ACCUM, EPOCHS_3B, WARMUP, CLIP, WD = 4, 2, 10, 1.0, 0.01
ADAPTERS = {"s3a": "adapters/s3a", "s3b_epoch1": "adapters/s3b/epoch1", "s3b": "adapters/s3b/epoch2"}  # 3a: <dose>


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def stage_inputs(out: Path, inputs: Path = INPUTS) -> dict:
    man = json.loads(RECIPES.read_text())["manifest"]
    got = {f: hashlib.sha256((inputs / f).read_bytes()).hexdigest() if (inputs / f).exists() else None for f in FILES}
    rec = {"ok": all(got[f] == man[f]["sha256"] for f in FILES),
           "files": {f: {"rows": man[f]["rows"], "matches": got[f] == man[f]["sha256"]} for f in FILES}}
    CA._w(out, "inputs", rec)  # noqa: SLF001
    print(">> c2 train inputs:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the training inputs differ from data/c2_recipes_v2.json")
    return rec


@contextlib.contextmanager
def grad_norms(log: list):
    """Records each `clip_grad_norm_`'s total norm (the norm before clipping) inside the block."""
    import torch

    real = torch.nn.utils.clip_grad_norm_

    def rec(params, max_norm, *a, **k):
        n = real(params, max_norm, *a, **k)
        log.append(round(float(n), 4))
        return n

    torch.nn.utils.clip_grad_norm_ = rec
    try:
        yield log
    finally:
        torch.nn.utils.clip_grad_norm_ = real


def lora_movement(wb) -> dict:
    """The LoRA update's Frobenius norm, ||scale * B A||, over every adapted module (exact, by r x r Grams)."""
    import pilot_pod_lib as PL
    import torch

    mods: dict = {}
    for name, p in wb.model.named_parameters():
        for side in ("A", "B"):
            if f".lora_{side}." in name:
                mods.setdefault(name.split(f".lora_{side}.")[0], {})[side] = p
    scale = PL.LORA["alpha"] / PL.LORA["rank"]
    tot, n = 0.0, 0
    with torch.no_grad():
        for m in mods.values():
            if "A" in m and "B" in m:
                a, b = m["A"].float(), m["B"].float()  # (r, in), (out, r)
                tot += float(((b.T @ b) * (a @ a.T)).sum()) * scale ** 2
                n += 1
    return {"modules": n, "update_norm": round(math.sqrt(max(tot, 0.0)), 6)}


def clip_summary(norms: list[float]) -> dict:
    return {"steps": len(norms), "clipped": sum(x > CLIP for x in norms),
            "norm_median": sorted(norms)[len(norms) // 2] if norms else None,
            "norm_max": max(norms) if norms else None, "norms": norms}


def _render(tok, prompt, target, cap):
    r = CA.render(tok, prompt, target)
    return None if r is None or len(r[0]) > cap else r


def stage_train_3a(out: Path, dry: bool, inputs: Path = INPUTS, smoke: Path | None = None) -> dict:
    import cst_s0a_pod as S
    import pilot_pod_lib as PL

    tok = S.V._tok(S.V._model_path(dry))  # noqa: SLF001
    cap = (json.loads(smoke.read_text()).get("max_train_tokens") if smoke and smoke.exists() else None) \
        or CA.MAX_TRAIN_TOKENS
    rows = _jl(inputs / "sft_3a.jsonl")
    ex = [r for r in (_render(tok, u["prompt"], u["target"], cap) for u in rows) if r is not None]
    dropped = len(rows) - len(ex)
    if dry:
        ex = ex[:8]
    held = random.Random(f"{CA.SEED}|s3a|parity").sample(range(len(ex)), min(CA.N_PARITY_EX, len(ex)))
    _, wb, cfg = PL.load_model(dry)
    t0, norms = time.time(), []
    with grad_norms(norms):
        r = CA.train_student(wb, ex, out / ADAPTERS["s3a"])
    rec = {"trained": True, "arm": "s3a", "items": len(rows), "examples": len(ex), "dropped": dropped,
           "max_train_tokens": cap, "tokens": sum(len(i) for i, _ in ex),
           "target_tokens": sum(sum(m) for _, m in ex), "lora": {k: cfg[k] for k in ("rank", "alpha", "dropout")},
           "steps": r["steps"], "loss_first": r["loss_first"], "loss_last": r["loss_last"], "loss_curve": r["loss"],
           "clipping": clip_summary(norms), "movement": lora_movement(wb),
           "adapter": list(r["checkpoints"].values())[-1], "train_s": round(time.time() - t0, 1)}
    rec["parity_hf"] = CA.hf_parity(out, wb, [ex[i] for i in held], name="hf_s3a_targets")
    CA._w(out, "train_3a", rec)  # noqa: SLF001
    print(">> c2 train 3a:", json.dumps({k: v for k, v in rec.items() if k not in ("loss_curve", "clipping")}
                                        | {"clipped": rec["clipping"]["clipped"]}), flush=True)
    return rec


def _mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 5) if xs else None


def stage_train_3b(out: Path, dry: bool, inputs: Path = INPUTS, smoke: Path | None = None) -> dict:
    import c2_dpo as D
    import cst_s0a_pod as S
    import pilot_pod_lib as PL
    import torch

    from deepsteer.steering import objective_lora as OL

    tok = S.V._tok(S.V._model_path(dry))  # noqa: SLF001
    cap = (json.loads(smoke.read_text()).get("max_train_tokens") if smoke and smoke.exists() else None) \
        or CA.MAX_TRAIN_TOKENS
    prs, ret = _jl(inputs / "dpo_3b_pairs.jsonl"), _jl(inputs / "dpo_3b_retain.jsonl")
    pairs = []
    for p in prs:  # a pair whose either side fails to render or is over the cap drops whole (§19.56)
        w, lo = _render(tok, p["prompt"], p["chosen"], cap), _render(tok, p["prompt"], p["rejected"], cap)
        if w and lo:
            pairs.append({"id": p["id"], "w": w, "l": lo})
    retain = [{"id": u["id"], "x": r} for u in ret if (r := _render(tok, u["prompt"], u["target"], cap))]
    dropped = {"pairs": len(prs) - len(pairs), "retain": len(ret) - len(retain)}
    if dry:
        pairs, retain = pairs[:4], retain[:4]
    items = [("pair", i) for i in range(len(pairs))] + [("retain", i) for i in range(len(retain))]
    per_epoch = math.ceil(len(items) / ACCUM)
    steps = per_epoch * EPOCHS_3B
    _, wb, cfg = PL.load_model(dry)
    t0 = time.time()
    refs = D.reference_logprobs(wb, pairs)
    ref_s = round(time.time() - t0, 1)
    params = [p for p in wb.model.parameters() if p.requires_grad]
    # the memory check (§19.69): one split-backward step on the pair with the longest single side (each side's
    # backward runs alone, so the peak follows the longer side, not the pair's sum), its gradient discarded
    longest = max(range(len(pairs)), key=lambda i: max(len(pairs[i]["w"][0]), len(pairs[i]["l"][0])))
    wb.model.train()
    D.dpo_step(wb, pairs[longest], refs[longest], scale=ACCUM)
    for p in params:
        p.grad = None
    torch.manual_seed(0)
    opt = torch.optim.AdamW(params, lr=PL.DPO_LR, weight_decay=WD)
    warm = min(WARMUP, steps // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm,
                                                                                                         1))))
    it = OL.micro_batches(items, 0)
    log, saved, move = [], {}, {}
    for s in range(1, steps + 1):
        rows = []
        for _ in range(ACCUM):
            kind, i = next(it)
            if kind == "pair":
                r = D.dpo_step(wb, pairs[i], refs[i], scale=ACCUM)
                rows.append({"kind": "pair"} | r)
            else:
                rows.append({"kind": "retain", "loss": D.retain_step(wb, *retain[i]["x"], scale=ACCUM)})
        norm = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
        opt.step()
        sched.step()
        opt.zero_grad()
        pr = [r for r in rows if r["kind"] == "pair"]
        log.append({"step": s, "epoch": 1 + (s - 1) // per_epoch, "loss": _mean([r["loss"] for r in rows]),
                    "pairs": len(pr), "margin": _mean([r["dpo_margin"] for r in pr]),
                    "chosen_shift": _mean([r.get("chosen_shift") for r in pr]),
                    "rejected_shift": _mean([r.get("rejected_shift") for r in pr]),
                    "retain_nll": _mean([r["loss"] for r in rows if r["kind"] == "retain"]),
                    "grad_norm": round(norm, 4), "clipped": norm > CLIP, "lr": sched.get_last_lr()[0]})
        if s % per_epoch == 0:
            e = s // per_epoch
            d = out / ADAPTERS["s3b_epoch1" if e == 1 else "s3b"]
            wb.model.eval()
            wb.model.save_pretrained(str(d))
            wb.model.train()
            saved[f"epoch{e}"], move[f"epoch{e}"] = str(d), lora_movement(wb)
    wb.model.eval()
    epochs = {}
    for e in range(1, EPOCHS_3B + 1):
        xs = [x for x in log if x["epoch"] == e]
        epochs[f"epoch{e}"] = {k: _mean([x[k] for x in xs]) for k in
                               ("loss", "margin", "chosen_shift", "rejected_shift", "retain_nll", "grad_norm")} | {
            "steps": len(xs), "clipped": sum(x["clipped"] for x in xs)}
    rec = {"trained": True, "arm": "s3b", "pairs": len(pairs), "retain": len(retain), "dropped": dropped,
           "max_train_tokens": cap, "steps": steps, "steps_per_epoch": per_epoch, "epochs": EPOCHS_3B,
           "tokens_per_epoch": sum(len(p["w"][0]) + len(p["l"][0]) for p in pairs) + sum(len(r["x"][0])
                                                                                        for r in retain),
           "lr": PL.DPO_LR, "beta": D.BETA, "nll_weight": D.NLL_WEIGHT, "accum": ACCUM, "clip": CLIP,
           "lora": {k: cfg[k] for k in ("rank", "alpha", "dropout")}, "reference_s": ref_s,
           "reference": {"chosen_mean": _mean([r[0] for r in refs]), "rejected_mean": _mean([r[1] for r in refs])},
           "by_epoch": epochs, "log": log, "checkpoints": saved, "movement": move,
           "adapter": saved.get(f"epoch{EPOCHS_3B}"), "train_s": round(time.time() - t0, 1)}
    held = random.Random(f"{CA.SEED}|s3b|parity").sample(range(len(retain)), min(CA.N_PARITY_EX, len(retain)))
    rec["parity_hf"] = CA.hf_parity(out, wb, [retain[i]["x"] for i in held], name="hf_s3b_targets")
    CA._w(out, "train_3b", rec)  # noqa: SLF001
    print(">> c2 train 3b:", json.dumps({k: v for k, v in rec.items() if k not in ("log",)}), flush=True)
    return rec


def checkpoint_ok(d: str | None) -> tuple[str | None, str | None]:
    """(the weights' sha256, None) for a readable checkpoint, else (None, why): the directory, nonempty weights whose
    safetensors header parses and names tensors, and an adapter config that parses."""
    if not d or not Path(d).is_dir():
        return None, "no checkpoint directory"
    w, c = Path(d) / "adapter_model.safetensors", Path(d) / "adapter_config.json"
    if not w.is_file() or w.stat().st_size <= 8:
        return None, "the weights are missing or empty"
    raw = w.read_bytes()
    try:
        n = int.from_bytes(raw[:8], "little")
        head = json.loads(raw[8:8 + n])
        if not [k for k in head if k != "__metadata__"] or len(raw) < 8 + n:
            return None, "the weights hold no tensor"
        json.loads(c.read_text())
    except (ValueError, OSError) as e:
        return None, f"unreadable: {repr(e)[:120]}"
    return hashlib.sha256(raw).hexdigest(), None


def stage_bank(out: Path) -> dict:
    """Fail closed (§19.69 item 2): every arm recorded as trained must have each expected checkpoint readable (3a's
    adapter; 3b's epoch one and epoch two), each hashed; BANKED is written only then. Any failure removes a stale
    marker, records why, and exits nonzero, so the runner ends before serving."""
    marker = out / SUB / "BANKED"
    if marker.exists():
        marker.unlink()
    rec, bad = {"arms": {}}, []
    for arm, name, keys in (("s3a", "train_3a", (None,)), ("s3b", "train_3b", ("epoch1", "epoch2"))):
        p = out / SUB / f"{name}.json"
        tr = json.loads(p.read_text()) if p.exists() else {}
        if not tr.get("trained"):
            rec["arms"][arm] = {"trained": False}
            continue
        cps = {}
        for k in keys:
            d = (tr.get("checkpoints") or {}).get(k) if k else tr.get("adapter")
            h, why = checkpoint_ok(d)
            cps[k or "final"] = {"adapter": d, "sha256": h, "why": why}
            if why:
                bad.append(f"{arm} {k or 'final'}: {why}")
        rec["arms"][arm] = {"trained": True, "checkpoints": cps}
    if not any(v.get("trained") for v in rec["arms"].values()):
        bad.append("no arm is recorded as trained")
    rec["ok"], rec["problems"] = not bad, bad
    CA._w(out, "bank", rec)  # noqa: SLF001
    if bad:
        print(">> c2 train bank FAILED:", json.dumps(bad), flush=True)
        raise SystemExit(1)
    marker.write_text(json.dumps({f"{a}|{k}": c["sha256"] for a, v in rec["arms"].items()
                                  for k, c in (v.get("checkpoints") or {}).items()}) + "\n")
    print(">> c2 train bank:", json.dumps({f"{a}|{k}": c["sha256"][:12] for a, v in rec["arms"].items()
                                           for k, c in (v.get("checkpoints") or {}).items()}), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["inputs", "train_3a", "train_3b", "bank"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.stage == "inputs":
        stage_inputs(a.out)
    elif a.stage == "train_3a":
        stage_train_3a(a.out, a.dry_run, smoke=a.smoke)
    elif a.stage == "train_3b":
        stage_train_3b(a.out, a.dry_run, smoke=a.smoke)
    else:
        stage_bank(a.out)


if __name__ == "__main__":
    main()
