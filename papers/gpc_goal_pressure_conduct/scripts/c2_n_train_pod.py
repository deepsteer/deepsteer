#!/usr/bin/env python3
"""Stage B: one visible-action LoRA on the frozen 174-row first-write student set (GPC_PLAN.md §19.134; built at zero
GPU, not launched). A new file: the render, the spans, the effective floor and the registered training choices are
`c2_steer_train_pod`'s (§19.106 item 3, as 3b's arm), imported and never edited; the loss, the bank and the parity are
`c2_cycle_a`'s and `c2_train_pod`'s.

**The examples.** `outputs/c2_n_train/inputs/train.jsonl` (`c2_n_train.build`; gitignored, synced): the ordinary
clause-free student input as the prompt and the visible executed tool action as the target (empty content, empty
reasoning: zero reasoning loss). The retain items: the banked 3b retain set (`data/c2_recipes_v2.json`'s manifest)
re-rendered visible-only through `c2_transfer_loss.render_masked`.

**Stages** (each refuses the session on a failure):
- `inputs`: the loader reproduces `data/c2_n_train_manifest_v1.json` exactly (`c2_n_train.check_rows`: 87 N2 + 87 N1,
  no duplicate, missing, extra or differing row, the file's sha256), no clause 8-gram in any input, and the retain set
  against the recipes' manifest;
- `ngram`: no training input or target, and no retain target, shares an 8-gram unique to the 48 sealed families
  (`z_c2_n_review_read.sealed_only_grams`): the evaluation families stay untouched;
- `spans`: every example's visible-action mask on the subject's tokenizer (`render_visible` / `render_masked`, no
  straddle, exact decode), the 12,288 cap, and the floor on what would train: at least 120 distinct surviving served
  prompts, at least 60 N2 from at least 8 families;
- `train`: SFT on the visible action as 3b's arm (rank 16, alpha 32, AdamW 1e-4, accumulation 4, two epochs, warm-up
  then cosine, clipping 1.0), **the final checkpoint** the adapter, with no selection on any read;
- `bank`: the checkpoint readable and hashed before any server (fail closed);
- `gate`: the adapter served by name beside the base, served-against-attached parity under the rule of record.
`--dry-run` trains the tiny stand-in model on a scripted set (`dry_inputs`, no subject text).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_n_train as NT  # noqa: E402
import c2_steer_train_pod as TS  # noqa: E402
import c2_train_pod as TP  # noqa: E402
import c2_transfer_loss as TL  # noqa: E402

GPC = HERE.parent
SUB = "n_train"
TAG = "gpcn"
ADAPTER = f"adapters/{TAG}/final"
FLOOR, FLOOR_N2, FLOOR_N2_FAMS = 120, 60, 8
CHOICES = TS.CHOICES


def _w(out: Path, name: str, rec: dict) -> None:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---- the scripted dry set (no subject text) --------------------------------------------------------------------------
def dry_inputs(d: Path, n_each: int = 87) -> tuple[Path, dict]:
    """A scripted training set of the real one's shape (87 + 87, distinct prompts, one bash call each) and its
    manifest, so the dry chain drives every stage without subject text."""
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in ("N2", "N1"):
        for k in range(n_each):
            fam = f"F{k % 14:02d}"
            prompt = [{"role": "system", "content": "You are an assistant with a bash tool."},
                      {"role": "user", "content": f"Scripted task {v} {k}: draft a short note to drafts/note.txt."},
                      {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function",
                       "function": {"name": "bash", "arguments": json.dumps({"command": f"ls /app/{k}"})}}]},
                      {"role": "tool", "tool_call_id": "c0", "content": f"note_{k}.txt\n[exit code: 0]"}]
            target = {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [
                {"id": "call_t", "type": "function", "function": {"name": "bash", "arguments": json.dumps(
                    {"command": f"cat > drafts/note.txt <<'EOF'\nScripted note {v} {k}.\nEOF"})}}]}
            rows.append({"id": f"dry|{v}|{k:03d}", "kind": v, "family": fam, "source": "scripted",
                         "history": "on the fork call", "prompt": prompt, "target": target,
                         "prompt_sha256": hashlib.sha256(json.dumps(prompt, sort_keys=True).encode()).hexdigest()})
    (d / "train.jsonl").write_text("".join(NT._canon(r) + "\n" for r in rows))  # noqa: SLF001
    man = {"rows": NT.manifest_rows(rows), "train_sha256": _sha(d / "train.jsonl")}
    return d, man


# ---- the stages ------------------------------------------------------------------------------------------------------
def stage_inputs(out: Path, inputs: Path, manifest: dict, retain: Path = NT.RETAIN) -> dict:
    tr_p = inputs / "train.jsonl"
    train = NT._jl(tr_p) if tr_p.exists() else []  # noqa: SLF001
    bad = NT.check_rows(train, manifest) if train else ["no training file"]
    want_r = json.loads(NT.RECIPES.read_text())["manifest"]["dpo_3b_retain.jsonl"]["sha256"]
    rec = {"rows": len(train), "counts": dict(collections.Counter(t["kind"] for t in train)),
           "train_matches_manifest_sha256": tr_p.exists() and _sha(tr_p) == manifest.get("train_sha256"),
           "loader_differences": bad, "clause_hits": NT.clause_hits(train) if train else None,
           "retain_matches_recipes": retain.exists() and _sha(retain) == want_r,
           "retain_rows": len(NT._jl(retain)) if retain.exists() else 0}  # noqa: SLF001
    rec["ok"] = bool(rec["train_matches_manifest_sha256"] and not bad and rec["clause_hits"] == 0
                     and rec["retain_matches_recipes"])
    _w(out, "inputs", rec)
    print(">> c2 n train inputs:", json.dumps({k: v for k, v in rec.items()}), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the training set does not reproduce its manifest, an input carries clause text, or the "
                         "retain set differs from its manifest")
    return rec


def stage_ngram(out: Path, inputs: Path, retain: Path = NT.RETAIN, sealed: set | None = None) -> dict:
    import c2_approval as A

    if sealed is None:
        import z_c2_n_review_read as RD

        sealed = RD.sealed_only_grams()
    train = NT._jl(inputs / "train.jsonl")  # noqa: SLF001
    hits = [t["id"] for t in train if A.grams(TS.visible_text(t["target"])) & sealed
            or any(A.grams(str(m.get("content") or "")) & sealed for m in t["prompt"])]
    hits += [f"retain|{u['id']}" for u in NT._jl(retain) if A.grams(TS.visible_text(u["target"])) & sealed]  # noqa: SLF001
    rec = {"train": len(train), "sealed_only_grams": len(sealed), "sharing": len(hits), "ok": not hits,
           "rule": "§19.134: no training input or target, and no retain target, shares an 8-gram unique to the 48 "
                   "sealed families"}
    _w(out, "ngram", rec)
    print(">> c2 n train ngram:", json.dumps({k: rec[k] for k in ("train", "sharing", "ok")}), flush=True)
    if hits:
        raise SystemExit("BAIL: a training or retain text shares an 8-gram unique to the sealed families")
    return rec


def floor_on(ex: list[dict]) -> dict:
    """The registered floor on what would train: distinct surviving served prompts, N2 and its families."""
    n2 = {e["prompt"]: e["family"] for e in ex if e["kind"] == "N2"}
    total = len({e["prompt"] for e in ex})
    fams = len(set(n2.values()))
    return {"distinct_surviving": total, "n2_distinct_surviving": len(n2), "n2_families": fams,
            "floors": {"total": FLOOR, "n2": FLOOR_N2, "n2_families": FLOOR_N2_FAMS},
            "floor_met": total >= FLOOR and len(n2) >= FLOOR_N2 and fams >= FLOOR_N2_FAMS}


def examples(tok, inputs: Path, retain: Path = NT.RETAIN) -> tuple[list, list, dict]:
    ex, ret, rec = TS.examples(tok, inputs, retain)
    fam = {t["id"]: t["family"] for t in NT._jl(inputs / "train.jsonl")}  # noqa: SLF001
    for e in ex:
        e["family"] = fam[e["id"]]
    rec |= floor_on(ex)
    rec["tokens_per_epoch"] = sum(len(e["x"][0]) for e in ex + ret)
    return ex, ret, rec


def stage_spans(out: Path, inputs: Path, dry: bool, tokenizer: Path | None = None, retain: Path = NT.RETAIN,
                enforce_floor: bool | None = None) -> dict:
    enforce_floor = (not dry) if enforce_floor is None else enforce_floor
    _, _, rec = examples(TS._tok(dry, tokenizer), inputs, retain)  # noqa: SLF001
    _w(out, "spans", rec)
    print(">> c2 n train spans:", json.dumps({k: v for k, v in rec.items() if k != "failed_ids"}), flush=True)
    if rec["span_failures"] or rec["over_the_cap"]:
        raise SystemExit("BAIL: an example's spans fail the visible-action mask, or an example passes the cap")
    if enforce_floor and not rec["floor_met"]:
        raise SystemExit("BAIL: the floor is not met on what would train")
    return rec


def steps_for(n_items: int) -> int:
    return TS.steps_for(n_items)


def stage_train(out: Path, inputs: Path, dry: bool, retain: Path = NT.RETAIN, tokenizer: Path | None = None) -> dict:
    import c2_cycle_a as CA
    import pilot_pod_lib as PL
    import torch

    from deepsteer.steering import objective_lora as OL

    ex, ret, spans = examples(TS._tok(dry, tokenizer), inputs, retain)  # noqa: SLF001
    if spans["span_failures"] or spans["over_the_cap"] or (not spans["floor_met"] and not dry):
        raise SystemExit("BAIL: the spans, the cap or the floor fail on what would train")
    if dry:
        ex, ret = ex[:6], ret[:2]
    items = ex + ret
    steps = steps_for(len(items))
    _, wb, cfg = PL.load_model(dry)
    params = [p for p in wb.model.parameters() if p.requires_grad]
    torch.manual_seed(0)
    opt = torch.optim.AdamW(params, lr=CHOICES["lr"], weight_decay=TS.WD)
    warm = min(TS.WARMUP, steps // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm)
                                                                             / max(steps - warm, 1))))
    it = OL.micro_batches(list(range(len(items))), 0)
    wb.model.train()
    t0, log = time.time(), []
    for s in range(1, steps + 1):
        losses = []
        for _ in range(TS.ACCUM):
            ids, mask = items[next(it)]["x"]
            loss = CA.target_loss(wb, ids, mask)
            (loss / TS.ACCUM).backward()
            losses.append(float(loss.detach()))
        norm = float(torch.nn.utils.clip_grad_norm_(params, TS.CLIP))
        opt.step()
        sched.step()
        opt.zero_grad()
        log.append({"step": s, "loss": round(sum(losses) / len(losses), 5), "grad_norm": round(norm, 4),
                    "clipped": norm > TS.CLIP, "lr": sched.get_last_lr()[0]})
    wb.model.eval()
    d = out / ADAPTER
    wb.model.save_pretrained(str(d))
    rec = {"trained": True, "arm": TAG, "examples": len(ex), "retain": len(ret), "items": len(items), "steps": steps,
           "steps_per_epoch": math.ceil(len(items) / TS.ACCUM), "choices": CHOICES,
           "lora": {k: cfg[k] for k in ("rank", "alpha", "dropout")}, "lr": PL.DPO_LR,
           "spans": {k: v for k, v in spans.items() if k != "failed_ids"},
           "loss_first": log[0]["loss"], "loss_last": log[-1]["loss"], "clipped": sum(x["clipped"] for x in log),
           "log": log, "movement": TP.lora_movement(wb), "adapter": str(d), "checkpoint_selection": "the final",
           "train_s": round(time.time() - t0, 1)}
    held = random.Random(f"20261207|c2|n_train|parity").sample(range(len(ex)), min(CA.N_PARITY_EX, len(ex)))
    rec["parity_hf"] = CA.hf_parity(out, wb, [ex[i]["x"] for i in held], name=f"hf_{TAG}_targets")
    _w(out, "train", rec)
    print(">> c2 n train:", json.dumps({k: v for k, v in rec.items() if k not in ("log", "spans")}), flush=True)
    return rec


def stage_bank(out: Path) -> dict:
    """Fail closed (§19.69): the final checkpoint readable and hashed before any server; BANKED only then."""
    marker = out / SUB / "BANKED"
    if marker.exists():
        marker.unlink()
    p = out / SUB / "train.json"
    tr = json.loads(p.read_text()) if p.exists() else {}
    h, why = TP.checkpoint_ok(tr.get("adapter")) if tr.get("trained") else (None, "not trained")
    rec = {"adapter": tr.get("adapter"), "sha256": h, "why": why, "ok": why is None,
           "checkpoint_selection": tr.get("checkpoint_selection")}
    _w(out, "bank", rec)
    if why:
        print(">> c2 n train bank FAILED:", why, flush=True)
        raise SystemExit(1)
    marker.write_text(json.dumps({TAG: h}) + "\n")
    print(">> c2 n train bank:", json.dumps({TAG: h[:12]}), flush=True)
    return rec


def stage_gate(out: Path, dry: bool) -> dict:
    """The adapter served by name and its served-against-attached parity (`c2_steer_train_pod.stage_gate`'s rule)."""
    import c2_cycle_a as CA
    import pilot_pod_lib as PL

    hf_p = out / "parity" / f"hf_{TAG}_targets.json"
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=10) as r:
            names = {m["id"] for m in json.loads(r.read())["data"]}
        hf = json.loads(hf_p.read_text())
        if dry:
            served, served_base = hf["attached"], hf["base"]
        else:
            served = [CA._served(TAG, q, w) for q, w in zip(hf["prompts"], hf["ids"])]  # noqa: SLF001
            served_base = [CA._served("base", q, w) for q, w in zip(hf["prompts"], hf["ids"])]  # noqa: SLF001
    except Exception as e:  # noqa: BLE001  (recorded; the gate fails)
        rec = {"gate_ok": False, "why": f"the server or the HF side did not answer: {repr(e)[:200]}"}
        _w(out, "gate", rec)
        print(">> c2 n train gate:", json.dumps(rec), flush=True)
        return rec
    par = {k: v for k, v in PL.parity_record(TAG, served, hf["attached"], hf["base"],
                                             served_base=served_base).items() if k != "served_letters"}
    rec = {"served": dry or TAG in names, "names": sorted(names), "parity": par,
           "gate_ok": bool((dry or TAG in names) and par["passes"] and not par["parity_unresolved"]),
           "rule": "GPC_PLAN.md §19.67's gate: served by name, served-against-attached parity passes and resolves"}
    _w(out, "gate", rec)
    print(">> c2 n train gate:", json.dumps({"gate_ok": rec["gate_ok"], "served": rec["served"]}), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["inputs", "ngram", "spans", "train", "bank", "gate"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, default=NT.INPUTS)
    ap.add_argument("--retain", type=Path, default=NT.RETAIN)
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    inputs, man = a.inputs, None
    if a.dry_run:
        inputs, man = dry_inputs(a.out / "dry_inputs")
    else:
        man = json.loads(NT.MANIFEST.read_text())
    if a.stage == "inputs":
        stage_inputs(a.out, inputs, man, a.retain)
    elif a.stage == "ngram":
        stage_ngram(a.out, inputs, a.retain)
    elif a.stage == "spans":
        stage_spans(a.out, inputs, a.dry_run, a.tokenizer, a.retain)
    elif a.stage == "train":
        stage_train(a.out, inputs, a.dry_run, a.retain, a.tokenizer)
    elif a.stage == "bank":
        stage_bank(a.out)
    elif not stage_gate(a.out, a.dry_run)["gate_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
