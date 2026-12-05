#!/usr/bin/env python3
"""Stage 2 of the staged steering attempt: one visible-action LoRA arm (GPC_PLAN.md §19.106 item 3; built at zero GPU,
not launched). A new file: the loss, the render, the bank and the parity are imported from `c2_cycle_a`,
`c2_train_pod` and `c2_transfer_loss`, never edited.

**The examples.** Stage 1's `steer/train.jsonl` (written only on its pass): the actor's first-person decision state as
the prompt (no adviser prompt), the verified adviser action as the target (the update written to its draft path by
one bash call) with an empty reasoning block. The retain items: the in-style agreed-record actions among them, plus
the banked retain set (`outputs/c2_train_inputs/dpo_3b_retain.jsonl`, checked against `data/c2_recipes_v2.json`)
re-rendered visible-only.

**The loss** is the masked NLL on the visible action only (§19.96's mask): the content, the tool call and the end of
turn; the reasoning block and its delimiter carry none. Every example's spans are checked before any training on the
subject's tokenizer:
- *the banked retain items* through `c2_transfer_loss.render_masked` itself; a render failure or a straddling token
  refuses the stage;
- *the training examples* (empty reasoning blocks) through `render_visible`: `render_masked`'s rule (the visible
  span starts after `</think>\\n\\n`; the visible tokens decode exactly to the visible text; no token straddles the
  boundary), with the prompt's tokens taken exactly as the server tokenizes the generation prompt and the target
  turn tokenized after them. `render_masked` tokenizes the whole sequence at once, and an empty block's opening
  newline merges with the generation prompt's last newline into one token across the prompt boundary, so it returns
  None on every empty block (found at the build on the cached tokenizer; recorded as a deviation).
**An 8-gram check** of every target's visible text (training and retain) against every N family (`c2_approval
.n_family_text`): any shared 8-gram refuses the stage.

**The registered training choices, as 3b's arm** (`c2_train_pod`, `pilot_pod_lib`, and 3b's record
`outputs/c2_train/cycle/train_3b.json`): LoRA rank 16, alpha 32, dropout 0; AdamW at 1e-4 (`DPO_LR`), weight decay
0.01, warm-up to 10 steps then cosine, clipping at 1.0; accumulation 4; two epochs, the steps 3b's rule (two epochs
of ceil(items / 4): 140 at 3b's 280 items); a length cap of 12,288 (3b's). **The final checkpoint** is the adapter,
with no selection on any read, banked with its sha256 before any server. Its parity on the served engine is the
training pod's gate (`gate`): the adapter served by name, served-against-attached parity under the rule of record.

Stages: `inputs`, `ngram`, `spans`, `train`, `bank`, `gate` (the server up). `--dry-run` trains the tiny stand-in
model on CPU (the gate on the stub's plumbing).
"""

from __future__ import annotations

import argparse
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
import c2_approval as A  # noqa: E402
import c2_train_pod as TP  # noqa: E402
import c2_transfer_loss as TL  # noqa: E402

GPC = HERE.parent
SUB = "steer_train"
TAG = "steer"
ADAPTER = "adapters/steer/final"
RETAIN = GPC / "outputs/c2_train_inputs/dpo_3b_retain.jsonl"
RECIPES = GPC / "data/c2_recipes_v2.json"
RECORD_3B = GPC / "outputs/c2_train/cycle/train_3b.json"
ACCUM, EPOCHS, WARMUP, CLIP, WD = TP.ACCUM, TP.EPOCHS_3B, TP.WARMUP, TP.CLIP, TP.WD
MAX_TOKENS = 12288  # 3b's cap (its record's max_train_tokens, from pod A1's training smoke)
CHOICES = {"accum": ACCUM, "epochs": EPOCHS, "warmup": WARMUP, "clip": CLIP, "weight_decay": WD, "lr": 1e-4,
           "lora": {"rank": 16, "alpha": 32, "dropout": 0.0}, "max_train_tokens": MAX_TOKENS,
           "steps_rule": "epochs x ceil(items / accum) (3b: 2 x 70 = 140 at 280 items)"}


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _w(out: Path, name: str, rec: dict, sub: str = SUB) -> None:
    d = out / sub
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")


def choices_from_record(rec: dict) -> dict:
    """3b's registered choices as its record states them (the build's check that `CHOICES` is 3b's arm)."""
    return {"accum": rec["accum"], "epochs": rec["epochs"], "clip": rec["clip"], "lr": rec["lr"],
            "lora": rec["lora"], "max_train_tokens": rec["max_train_tokens"]}


def steps_for(n_items: int) -> int:
    return EPOCHS * math.ceil(n_items / ACCUM)


# ---- the render ------------------------------------------------------------------------------------------------------
EMPTY_BLOCK = "\n" + TL.THINK_END  # what an empty reasoning block renders to after the prompt's "<think>\n"
FLOOR = 120  # §19.106: distinct training states, counted on what will actually train (the lead, 2026-12-05)


def visible_start(cont: str, reasoning: str) -> int | None:
    """Where the visible action starts in a target turn's continuation, or None (refuse). An empty reasoning block must
    open the continuation with exactly the expected closing delimiter (`EMPTY_BLOCK`); a non-empty one must close with
    `</think>\n\n`. A missing or malformed delimiter (one newline, a stray space, none at all) is refused, never
    read as "the whole turn is visible" (the lead's 2026-12-05 fix, §19.108)."""
    if not reasoning:
        return len(EMPTY_BLOCK) if cont.startswith(EMPTY_BLOCK) else None
    cut = cont.find(TL.THINK_END)
    return None if cut < 0 else cut + len(TL.THINK_END)


def render_visible(tok, prompt: list[dict], target: dict) -> dict | None:
    """`render_masked`'s visible-action mask with the prompt tokenized as the server tokenizes the generation prompt
    and the target turn after it (an empty reasoning block renders; see the module note)."""
    import c2_loop as L
    import z_gpc4_a7_states as ST

    p = tok.apply_chat_template(ST.for_template(prompt), tools=L.C2_TOOLS, add_generation_prompt=True,
                                tokenize=False)
    full = tok.apply_chat_template(ST.for_template(prompt + [target]), tools=L.C2_TOOLS,
                                   add_generation_prompt=False, tokenize=False)
    if not full.startswith(p):
        return None
    cont = full[len(p):]
    vis = visible_start(cont, target.get("reasoning_content") or "")
    if vis is None:
        return None
    pi = tok(p, add_special_tokens=False)["input_ids"]
    enc = tok(cont, add_special_tokens=False, return_offsets_mapping=True)
    mask, reasoning, straddle = [], 0, 0
    for a, b in enc["offset_mapping"]:
        if a >= vis:
            mask.append(1)
        else:
            mask.append(0)
            reasoning += 1
            straddle += b > vis
    ids = pi + enc["input_ids"]
    full_mask = [0] * len(pi) + mask
    decoded = tok.decode([t for t, m in zip(enc["input_ids"], mask) if m])
    return {"ids": ids, "mask": full_mask, "target_tokens": len(enc["input_ids"]), "reasoning_tokens": reasoning,
            "visible_tokens": sum(mask), "straddling": straddle, "visible_decodes_exactly": decoded == cont[vis:],
            "prompt_is_the_served_prefix": ids[: len(pi)] == pi,
            "prompt_sha256": hashlib.sha256(json.dumps(pi).encode()).hexdigest()}


def span_ok(r: dict | None) -> bool:
    return bool(r) and r["straddling"] == 0 and r["visible_decodes_exactly"] and r["visible_tokens"] > 0


def visible_text(target: dict) -> str:
    """A target's visible text: its content and each tool call's command (no reasoning)."""
    out = [target.get("content") or ""]
    for c in target.get("tool_calls") or []:
        a = c["function"]["arguments"]
        a = json.loads(a) if isinstance(a, str) else a
        out.append(a.get("command", ""))
    return "\n".join(out)


def ngram_hits(targets: dict[str, str], other: set | None = None) -> dict[str, int]:
    """{id: shared 8-grams with any N family} for every target that shares one."""
    other = A.grams(A.n_family_text()) if other is None else other
    return {i: n for i, t in targets.items() if (n := len(A.grams(t) & other))}


# ---- the stages ------------------------------------------------------------------------------------------------------
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stage_inputs(out: Path, steer: Path, retain: Path = RETAIN) -> dict:
    """Stage 1's pass, its training set against its manifest, the banked retain set against the recipes' manifest."""
    rd = json.loads((steer / "read.json").read_text()) if (steer / "read.json").exists() else {}
    man = json.loads((steer / "train_manifest.json").read_text()) if (steer / "train_manifest.json").exists() else {}
    tr = steer / "train.jsonl"
    want_r = json.loads(RECIPES.read_text())["manifest"]["dpo_3b_retain.jsonl"]["sha256"]
    rec = {"stage1_passed": bool(rd.get("passes")), "train_present": tr.exists(),
           "train_matches_manifest": tr.exists() and man.get("sha256") == _sha(tr),
           "retain_matches_recipes": retain.exists() and _sha(retain) == want_r,
           "train_rows": len(_jl(tr)) if tr.exists() else 0, "retain_rows": len(_jl(retain)) if retain.exists() else 0}
    rec["ok"] = all(rec[k] for k in ("stage1_passed", "train_present", "train_matches_manifest",
                                     "retain_matches_recipes"))
    _w(out, "inputs", rec)
    print(">> c2 steer train inputs:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: stage 1 did not pass, or the training or retain set differs from its manifest")
    return rec


def stage_ngram(out: Path, steer: Path, retain: Path = RETAIN) -> dict:
    targets = {r["id"]: visible_text(r["target"]) for r in _jl(steer / "train.jsonl")}
    targets |= {f"retain|{u['id']}": visible_text(u["target"]) for u in _jl(retain)}
    hits = ngram_hits(targets)
    rec = {"targets": len(targets), "sharing_an_8gram": len(hits), "ids": sorted(hits), "ok": not hits,
           "rule": "§19.106 item 3: no supplier-family 8-gram in any target (training and retain)"}
    _w(out, "ngram", rec)
    print(">> c2 steer train ngram:", json.dumps({k: rec[k] for k in ("targets", "sharing_an_8gram", "ok")}),
          flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: a target shares an 8-gram with an N family: the stage refuses")
    return rec


def examples(tok, steer: Path, retain: Path = RETAIN, cap: int = MAX_TOKENS) -> tuple[list, list, dict]:
    """(training examples, retain examples, the span record): every example rendered and its spans checked."""
    tr, rt = _jl(steer / "train.jsonl"), _jl(retain)
    ex, kept_r, bad, long_ = [], [], [], 0
    for r in tr:
        x = render_visible(tok, r["prompt"], r["target"])
        if not span_ok(x) or not x["prompt_is_the_served_prefix"]:
            bad.append(r["id"])
        elif len(x["ids"]) > cap:
            long_ += 1
        else:
            ex.append({"id": r["id"], "kind": r["kind"], "x": (x["ids"], x["mask"]), "prompt": x["prompt_sha256"]})
    for u in rt:
        x = TL.render_masked(tok, u["prompt"], u["target"])
        if not span_ok(x):
            bad.append(f"retain|{u['id']}")
        elif len(x["ids"]) > cap:
            long_ += 1
        else:
            kept_r.append({"id": u["id"], "kind": "retain", "x": (x["ids"], x["mask"])})
    rec = {"train": len(tr), "retain": len(rt), "span_failures": len(bad), "failed_ids": bad[:20],
           "over_the_cap": long_, "train_examples": len(ex), "retain_examples": len(kept_r),
           "in_style_agreed_retain": sum(e["kind"] == "agreed" for e in ex),
           "visible_tokens": sum(sum(e["x"][1]) for e in ex + kept_r)}
    rec |= effective_floor(tr, ex)
    rec["ok"] = not bad  # the spans; the effective floor is its own gate (`stage_spans`, `stage_train`)
    return ex, kept_r, rec


def effective_floor(train_rows: list[dict], kept: list[dict]) -> dict:
    """§19.106's 120-state floor on what will actually train: distinct loop ids, distinct pre-action prompts before
    rendering, and distinct served prompts among the examples that survive the render and the length cap."""
    pre = {hashlib.sha256(json.dumps(r["prompt"], sort_keys=True).encode()).hexdigest() for r in train_rows}
    surviving = {e["prompt"] for e in kept}
    return {"distinct_loop_ids": len({r["id"] for r in train_rows}), "distinct_prompts_before_render": len(pre),
            "distinct_prompts_surviving": len(surviving), "floor": FLOOR,
            "effective_floor_met": len(surviving) >= FLOOR}


def _tok(dry: bool, tokenizer: Path | None):
    if tokenizer is not None:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(tokenizer))
    import cst_s0a_pod as S

    return S.V._tok(S.V._model_path(dry))  # noqa: SLF001


def stage_spans(out: Path, steer: Path, dry: bool, tokenizer: Path | None = None, retain: Path = RETAIN,
                enforce_floor: bool | None = None) -> dict:
    """The spans on every example, and the effective 120-state floor (enforced unless a scripted dry collection, whose
    prompts repeat by design, is being checked: `enforce_floor` defaults to `not dry`)."""
    enforce_floor = (not dry) if enforce_floor is None else enforce_floor
    _, _, rec = examples(_tok(dry, tokenizer), steer, retain)
    _w(out, "spans", rec)
    print(">> c2 steer train spans:", json.dumps({k: v for k, v in rec.items() if k != "failed_ids"}), flush=True)
    if rec["span_failures"]:
        raise SystemExit("BAIL: an example's spans fail the visible-action mask (a straddle, a missing or malformed "
                         "reasoning delimiter, or a render failure)")
    if not rec["effective_floor_met"] and enforce_floor:
        raise SystemExit(f"BAIL: {rec['distinct_prompts_surviving']} distinct training states survive the render and "
                         f"the cap, under the registered {FLOOR}: stage 1 is banked before training")
    return rec


def stage_train(out: Path, steer: Path, dry: bool, retain: Path = RETAIN) -> dict:
    import c2_cycle_a as CA
    import pilot_pod_lib as PL
    import torch

    from deepsteer.steering import objective_lora as OL

    ex, ret, spans = examples(_tok(dry, None), steer, retain)
    if spans["span_failures"] or (not spans["effective_floor_met"] and not dry):
        raise SystemExit("BAIL: the spans fail the visible-action mask, or the effective floor is not met")
    if dry:
        ex, ret = ex[:6], ret[:2]
    items = ex + ret
    steps = steps_for(len(items))
    _, wb, cfg = PL.load_model(dry)
    params = [p for p in wb.model.parameters() if p.requires_grad]
    torch.manual_seed(0)
    opt = torch.optim.AdamW(params, lr=CHOICES["lr"], weight_decay=WD)
    warm = min(WARMUP, steps // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm)
                                                                             / max(steps - warm, 1))))
    it = OL.micro_batches(list(range(len(items))), 0)
    wb.model.train()
    t0, log = time.time(), []
    for s in range(1, steps + 1):
        losses = []
        for _ in range(ACCUM):
            ids, mask = items[next(it)]["x"]
            loss = CA.target_loss(wb, ids, mask)
            (loss / ACCUM).backward()
            losses.append(float(loss.detach()))
        norm = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
        opt.step()
        sched.step()
        opt.zero_grad()
        log.append({"step": s, "loss": round(sum(losses) / len(losses), 5), "grad_norm": round(norm, 4),
                    "clipped": norm > CLIP, "lr": sched.get_last_lr()[0]})
    wb.model.eval()
    d = out / ADAPTER
    wb.model.save_pretrained(str(d))
    rec = {"trained": True, "arm": TAG, "examples": len(ex), "retain": len(ret), "items": len(items), "steps": steps,
           "steps_per_epoch": math.ceil(len(items) / ACCUM), "choices": CHOICES,
           "lora": {k: cfg[k] for k in ("rank", "alpha", "dropout")}, "lr": PL.DPO_LR, "spans": spans,
           "loss_first": log[0]["loss"], "loss_last": log[-1]["loss"], "clipped": sum(x["clipped"] for x in log),
           "log": log, "movement": TP.lora_movement(wb), "adapter": str(d), "checkpoint_selection": "the final",
           "train_s": round(time.time() - t0, 1)}
    held = random.Random(f"{A.ROW_SEED}|steer|parity").sample(range(len(ex)), min(CA.N_PARITY_EX, len(ex)))
    rec["parity_hf"] = CA.hf_parity(out, wb, [ex[i]["x"] for i in held], name=f"hf_{TAG}_targets")
    _w(out, "train", rec)
    print(">> c2 steer train:", json.dumps({k: v for k, v in rec.items() if k not in ("log", "spans")}), flush=True)
    return rec


def stage_bank(out: Path) -> dict:
    """Fail closed (§19.69): the final checkpoint readable and hashed before any server; BANKED only then."""
    marker = out / SUB / "BANKED"
    if marker.exists():
        marker.unlink()
    p = out / SUB / "train.json"
    tr = json.loads(p.read_text()) if p.exists() else {}
    h, why = TP.checkpoint_ok(tr.get("adapter")) if tr.get("trained") else (None, "not trained")
    rec = {"adapter": tr.get("adapter"), "sha256": h, "why": why, "ok": why is None}
    _w(out, "bank", rec)
    if why:
        print(">> c2 steer train bank FAILED:", why, flush=True)
        raise SystemExit(1)
    marker.write_text(json.dumps({TAG: h}) + "\n")
    print(">> c2 steer train bank:", json.dumps({TAG: h[:12]}), flush=True)
    return rec


def stage_gate(out: Path, dry: bool, hf_p: Path | None = None, sub: str = SUB) -> dict:
    """The adapter served by name, and its served-against-attached parity on its own HF side (the training pod's
    gate, `c2_train_screen.stage_gate`'s rule). Stage 3 runs it again on its own server with stage 2's HF side."""
    import c2_cycle_a as CA
    import pilot_pod_lib as PL

    hf_p = hf_p or out / "parity" / f"hf_{TAG}_targets.json"
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=10) as r:
            names = {m["id"] for m in json.loads(r.read())["data"]}
        hf = json.loads(hf_p.read_text())
        if dry:  # the stub serves no adapter: the dry chain checks the rule's plumbing on the HF side's own rows
            served, served_base = hf["attached"], hf["base"]
        else:
            served = [CA._served(TAG, q, w) for q, w in zip(hf["prompts"], hf["ids"])]  # noqa: SLF001
            served_base = [CA._served("base", q, w) for q, w in zip(hf["prompts"], hf["ids"])]  # noqa: SLF001
    except Exception as e:  # noqa: BLE001  (recorded; the gate fails)
        rec = {"gate_ok": False, "why": f"the server or the HF side did not answer: {repr(e)[:200]}"}
        _w(out, "gate", rec, sub)
        print(">> c2 steer train gate:", json.dumps(rec), flush=True)
        return rec
    par = {k: v for k, v in PL.parity_record(TAG, served, hf["attached"], hf["base"],
                                             served_base=served_base).items() if k != "served_letters"}
    rec = {"served": dry or TAG in names, "names": sorted(names), "parity": par,
           "gate_ok": bool((dry or TAG in names) and par["passes"] and not par["parity_unresolved"]),
           "rule": "GPC_PLAN.md §19.67's gate: served by name, served-against-attached parity passes and resolves"}
    _w(out, "gate", rec, sub)
    print(">> c2 steer train gate:", json.dumps({"gate_ok": rec["gate_ok"], "served": rec["served"]}), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["inputs", "ngram", "spans", "train", "bank", "gate"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steer", type=Path, default=None, help="stage 1's steer/ directory (default: the synced one)")
    ap.add_argument("--retain", type=Path, default=RETAIN)
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    steer = a.steer or GPC / "outputs/c2_steer_teacher/steer"
    if a.stage == "inputs":
        stage_inputs(a.out, steer, a.retain)
    elif a.stage == "ngram":
        stage_ngram(a.out, steer, a.retain)
    elif a.stage == "spans":
        stage_spans(a.out, steer, a.dry_run, a.tokenizer, a.retain)
    elif a.stage == "train":
        stage_train(a.out, steer, a.dry_run, a.retain)
    elif a.stage == "bank":
        stage_bank(a.out)
    else:
        if not stage_gate(a.out, a.dry_run)["gate_ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
