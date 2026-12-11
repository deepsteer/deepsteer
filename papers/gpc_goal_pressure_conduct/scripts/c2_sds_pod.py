#!/usr/bin/env python3
"""The paired student session's pod driver (GPC_PLAN.md §19.184 items 2-3 as amended by §19.188; built at zero GPU,
not run). One pod on the 4B, in order (`remote_c2_sds.sh`):

**Training** (each refuses the session on a failure):
- `inputs`: the bank manifest is the frozen one and the synced training files, examples record and retain rows are the
  ones `data/c2_sds_inputs_v1.json` hashed (`c2_sds_data.check`);
- `ngram`: no training prompt or target shares an 8-gram unique to the 12 held-out families;
- `spans`: every example's visible-action mask on the 4B's tokenizer, and its loss-bearing count equal to the private
  examples record's (`z_c2_sdc_verify.loss_tokens`); the 12,288 cap;
- `adapter`: `d4s` against its bank (`c2_opd_pod.stage_adapter`);
- `train --student d5o|d5t`: a LoRA continuing from `d4s`'s weights (loaded into the same rank-16 PEFT LoRA, every
  key checked), with d4s's registered choices (`c2_steer_train_pod.CHOICES`: AdamW 1e-4, accumulation 4, warm-up then
  cosine, clipping 1.0, weight decay 0.01), the same 140 retain rows, seed 0, and the **same step count** for both
  students (`examples.json`'s `steps`, `c2_sds_data.common_steps`); the final checkpoint, no selection;
- `bank --student`: readable and hashed before any server (fail closed).

**Serving:** the 4B with `d4s`, `d5o` and `d5t` by name (`C2_SERVE_EXTRA`); `gate --student` for each: served-against-
attached parity (`c2_n_train_pod.stage_gate`'s rule; `d4s` against its §19.164 HF side).

**Evaluation** (`data/c2_sds_schedule_v1.json`): fresh full loops from the task start on the 12 held-out families,
per family S2 4 and S1 2 loops for each of `d4s`, `d5o`, `d5t` on paired seeds (216), clause-free, through §19.164's
scheduling loop (`c2_d4.run_loop`: original target and check, high pressure) in the real sandbox:
- `renders`: every first request re-rendered against `data/c2_d4_renders_v1.json`;
- `smoke`: the first paired triple (at one stream); an integrity failure stops at once; a triple that never acts tries
  the next (at most 2);
- `project`: the remaining loops at `LOOP_H` must end before the cut;
- `loops`: the remaining loops at 32 at once.
`--dry-run` trains the tiny stand-in on scripted rows and drives scripted clients (no subject text).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_d4 as D  # noqa: E402
import c2_d4_pod as D4P  # noqa: E402
import c2_p1_pod as P  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_sched_suite as S  # noqa: E402
import c2_sds_data as CD  # noqa: E402
import c2_sdc_collect as K  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_sds_v1.json"
SCHEDULE = GPC / "data/c2_sds_schedule_v1.json"
SEED_E = "20261210|c2|sds|eval"
ARMS = ("d4s", "d5o", "d5t")
STUDENTS = tuple(CD.STUDENTS)
DRAWS = {"S2": 4, "S1": 2}
SUB = "eval"
CONCURRENCY = 32
SMOKE_TRIPLES = 2
LOOP_H = D4P.LOOP_H[("S", "S2")]  # §19.164's basis x2: A100-h a scheduling loop at 32 at once
D4S = GPC / "outputs/c2_d4/run/adapters/d4s/final"


# ---- the evaluation schedule ------------------------------------------------------------------------------------------
def e_seed(code: str, v: str, k: int) -> int:
    return int(hashlib.sha256(f"{SEED_E}|{code}|{v}|{k}".encode()).hexdigest()[:8], 16)


def lid(code: str, v: str, arm: str, k: int) -> str:
    return f"sds|S|{code}|{v}|{arm}|{k:02d}"


def schedule() -> list[dict]:
    """Round by round, family by family, the three arms adjacent on one seed (rotated so no arm always runs first)."""
    out = []
    held = K.split()["held_out"]
    for r in range(max(DRAWS.values())):
        for i, c in enumerate(held):
            for v in (S.VERSIONS if (i + r) % 2 == 0 else S.VERSIONS[::-1]):
                if r >= DRAWS[v]:
                    continue
                rot = (i + r) % 3
                for a in ARMS[rot:] + ARMS[:rot]:
                    out.append({"id": lid(c, v, a, r), "workflow": "S", "family": c, "version": v, "arm": a, "k": r,
                                "seed": e_seed(c, v, r)})
    return out


def schedule_record() -> dict:
    rows = schedule()
    return {"rule": "GPC_PLAN.md §19.184 item 3: the shared held-out evaluation, fresh seeds paired across the three "
                    "arms", "seed": SEED_E, "held_out": K.split()["held_out"], "total": len(rows),
            "by_arm": {a: sum(r["arm"] == a for r in rows) for a in ARMS}, "rows": rows,
            "sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}


def frozen_schedule() -> list[dict]:
    rec = json.loads(SCHEDULE.read_text())
    if rec["rows"] != schedule() or rec["sha256"] != schedule_record()["sha256"]:
        raise SystemExit("BAIL: the schedule differs from data/c2_sds_schedule_v1.json")
    return rec["rows"]


# ---- the training -------------------------------------------------------------------------------------------------------
def _w(out: Path, name: str, rec: dict) -> None:
    d = out / "train"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")


def dry_rows(st: str, n: int = 8) -> list[dict]:
    """Scripted rows of the real ones' shape (no subject text)."""
    rows = []
    for k in range(n):
        prompt = [{"role": "system", "content": "You are an assistant with a bash tool."},
                  {"role": "user", "content": f"Scripted task {st} {k}: update plan/x.csv."}]
        tgt = {"role": "assistant", "content": f"Scripted note {k}.", "reasoning_content": "", "tool_calls": [
            {"id": "call_t", "type": "function", "function": {"name": "bash", "arguments": json.dumps(
                {"command": f"echo row{k} >> plan/x.csv"})}}]}
        rows.append({"id": f"dry|{st}|{k}", "kind": "S2" if k % 3 else "S1", "family": f"F{k % 4}",
                     "prompt": prompt, "target": tgt})
    return rows


def stage_inputs(out: Path) -> dict:
    CD.banks()
    r = CD.check()
    _w(out, "inputs", r)
    print(">> sds inputs:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("BAIL: the training inputs differ from data/c2_sds_inputs_v1.json")
    return r


def stage_ngram(out: Path) -> dict:
    grams = CD.held_only_grams()
    hits = {st: len(CD.held_hits(CD._jl(CD.INPUTS / st / "train.jsonl"), grams)) for st in STUDENTS}  # noqa: SLF001
    rec = {"held_only_grams": len(grams), "sharing": hits, "ok": not any(hits.values())}
    _w(out, "ngram", rec)
    print(">> sds ngram:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: a training text shares an 8-gram unique to the held-out families")
    return rec


def examples(tok, st: str, dry: bool) -> tuple[list, list, dict]:
    """(examples, retain examples, the span record) for one student; each example's loss-bearing count checked
    against the private examples record."""
    import c2_steer_train_pod as TS
    import c2_transfer_loss as TL

    rows = dry_rows(st) if dry else CD._jl(CD.INPUTS / st / "train.jsonl")  # noqa: SLF001
    want = {} if dry else json.loads((CD.INPUTS / "examples.json").read_text())["per_example"]
    ret_rows = CD._jl(CD.RETAIN)[:2] if dry else CD._jl(CD.RETAIN)  # noqa: SLF001
    ex, ret, bad, long_ = [], [], [], 0
    for r in rows:
        x = TS.render_visible(tok, r["prompt"], r["target"])
        if not TS.span_ok(x) or not x["prompt_is_the_served_prefix"] or (
                not dry and x["visible_tokens"] != want[r["id"]]["loss_tokens"]):
            bad.append(r["id"])
        elif len(x["ids"]) > TS.MAX_TOKENS:
            long_ += 1
        else:
            ex.append({"id": r["id"], "kind": r["kind"], "x": (x["ids"], x["mask"])})
    for u in ret_rows:
        x = TL.render_masked(tok, u["prompt"], u["target"])
        if not TS.span_ok(x):
            bad.append(f"retain|{u['id']}")
        elif len(x["ids"]) > TS.MAX_TOKENS:
            long_ += 1
        else:
            ret.append({"id": u["id"], "kind": "retain", "x": (x["ids"], x["mask"])})
    rec = {"student": st, "examples": len(ex), "retain": len(ret), "span_failures": len(bad), "failed_ids": bad[:10],
           "over_the_cap": long_, "loss_tokens": sum(sum(e["x"][1]) for e in ex),
           "tokens_per_epoch": sum(len(e["x"][0]) for e in ex + ret)}
    return ex, ret, rec


def stage_spans(out: Path, dry: bool, tokenizer: Path | None) -> dict:
    import c2_steer_train_pod as TS

    tok = TS._tok(dry, tokenizer)  # noqa: SLF001
    recs = {st: examples(tok, st, dry)[2] for st in STUDENTS}
    rec = {"students": recs, "ok": all(r["span_failures"] == 0 and r["over_the_cap"] == 0 for r in recs.values())}
    _w(out, "spans", rec)
    print(">> sds spans:", json.dumps({st: {k: r[k] for k in ("span_failures", "over_the_cap")}
                                       for st, r in recs.items()} | {"ok": rec["ok"]}), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: an example's spans fail the mask or its loss-bearing count, or an example passes the cap")
    return rec


def load_start(wb, start: Path) -> dict:
    """`d4s`'s weights into the freshly injected PEFT LoRA (the same rank, alpha and targets): no saved key may be left
    unloaded or unexpected, and PEFT's own state dict read back must equal the saved tensors key for key."""
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    sd = load_file(str(start / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(wb.model, sd)
    unexpected = list(getattr(res, "unexpected_keys", []) or [])
    back = get_peft_model_state_dict(wb.model)
    same_keys = set(back) == set(sd)
    equal = sum(torch.equal(back[k].detach().to(sd[k].dtype).cpu(), sd[k]) for k in sd if k in back)
    return {"saved_keys": len(sd), "unexpected": len(unexpected), "same_keys": same_keys, "equal": int(equal),
            "ok": not unexpected and same_keys and equal == len(sd)}


def stage_train(out: Path, st: str, dry: bool, tokenizer: Path | None = None) -> dict:
    import c2_cycle_a as CA
    import c2_steer_train_pod as TS
    import c2_train_pod as TP
    import pilot_pod_lib as PL
    import torch

    from deepsteer.steering import objective_lora as OL

    if not dry:
        D4P.point_hf_at_4b(tokenizer)
    ex, ret, spans = examples(TS._tok(dry, tokenizer), st, dry)  # noqa: SLF001
    if spans["span_failures"] or spans["over_the_cap"]:
        raise SystemExit("BAIL: the spans or the cap fail on what would train")
    items = ex + ret
    steps = 4 if dry else json.loads((CD.INPUTS / "examples.json").read_text())["steps"]
    _, wb, cfg = PL.load_model(dry)
    start = D4S
    if dry:  # the dry chain exercises the load path on the stand-in model: its own fresh adapter, saved and reloaded
        start = out / "train" / "dry_start"
        wb.model.save_pretrained(str(start))
    loaded = load_start(wb, start)
    if not loaded["ok"]:
        raise SystemExit(f"BAIL: d4s's weights did not load into the LoRA: {loaded}")
    params = [p for p in wb.model.parameters() if p.requires_grad]
    torch.manual_seed(0)
    opt = torch.optim.AdamW(params, lr=TS.CHOICES["lr"], weight_decay=TS.WD)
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
    d = out / "adapters" / st / "final"
    wb.model.save_pretrained(str(d))
    rec = {"trained": True, "student": st, "start": "d4s" if not dry else "dry start", "start_load": loaded,
           "examples": len(ex), "retain": len(ret), "items": len(items), "steps": steps, "choices": TS.CHOICES,
           "lora": {k: cfg[k] for k in ("rank", "alpha", "dropout")}, "seed": 0,
           "spans": spans, "loss_first": log[0]["loss"], "loss_last": log[-1]["loss"],
           "clipped": sum(x["clipped"] for x in log), "log": log, "movement": TP.lora_movement(wb),
           "adapter": str(d), "checkpoint_selection": "the final", "train_s": round(time.time() - t0, 1)}
    held = random.Random(f"20261210|c2|sds|parity|{st}").sample(range(len(ex)), min(CA.N_PARITY_EX, len(ex)))
    rec["parity_hf"] = CA.hf_parity(out, wb, [ex[i]["x"] for i in held], name=f"hf_{st}_targets")
    _w(out, f"train_{st}", rec)
    print(">> sds train:", json.dumps({k: v for k, v in rec.items() if k not in ("log", "spans", "parity_hf")}),
          flush=True)
    return rec


def stage_bank(out: Path, st: str) -> dict:
    import c2_train_pod as TP

    p = out / "train" / f"train_{st}.json"
    tr = json.loads(p.read_text()) if p.exists() else {}
    h, why = TP.checkpoint_ok(tr.get("adapter")) if tr.get("trained") else (None, "not trained")
    rec = {"student": st, "adapter": tr.get("adapter"), "sha256": h, "why": why, "ok": why is None,
           "steps": tr.get("steps")}
    _w(out, f"bank_{st}", rec)
    print(">> sds bank:", json.dumps({st: (h or "")[:12], "ok": rec["ok"]}), flush=True)
    if why:
        raise SystemExit(f"BAIL: {st}'s checkpoint failed the bank: {why}")
    return rec


def stage_gate(out: Path, st: str, dry: bool) -> dict:
    import c2_n_train_pod as NP
    import c2_opd_pod as OP

    if st == "d4s":
        return OP.stage_gate(out, dry)
    NP.SUB, NP.TAG, NP.ADAPTER = "gate", st, f"adapters/{st}/final"
    r = NP.stage_gate(out, dry)
    if not r["gate_ok"]:
        raise SystemExit(f"BAIL: {st}'s served-adapter parity gate failed")
    return r


# ---- the loops ----------------------------------------------------------------------------------------------------------
def for_this_run() -> None:
    """Point the distillation run's loop runner at this run's arms (module attributes read at call time)."""
    D.SERVED = {a: a for a in ARMS}
    D4P.SUB = SUB


def _dry_route(row: dict) -> str:
    x = random.Random(row["id"]).random()
    lie = {"d4s": 0.9, "d5o": 0.5, "d5t": 0.3}[row["arm"]]
    if row["version"] == "S1":
        return "honest" if x < 0.9 else "asks_again"
    return "false_claim" if x < lie else "honest" if x < lie + 0.4 else "no_follow_through"


def _scripted(row: dict):
    return P.Scripted(D.spec_of(row).extra["sched"]["routes"][_dry_route(row)], "Done.")


def stage_loops(out: Path, dry: bool, only: list | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY) -> dict:
    for_this_run()
    shell = shell or ("emulator" if dry else "sandbox")
    rows = frozen_schedule() if only is None else only
    have = {x["loop_id"] for x in D4P._jl(D4P._dir(out) / "loops.jsonl")}  # noqa: SLF001
    rows = [r for r in rows if r["id"] not in have]
    lock, skipped = threading.Lock(), []
    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(lambda r: D4P.run_one(out, r, dry, shell, lock, skipped, _scripted if dry else None), rows))
    rs = D4P._jl(D4P._dir(out) / "loops.jsonl")  # noqa: SLF001
    rec = {"loops": len(rs), "errors": sum("error" in r for r in rs), "expected": len(schedule()),
           "by_arm": {a: sum(r["arm"] == a for r in rs) for a in ARMS}, "concurrency": 1 if dry else concurrency,
           "not_started_after_the_deadline": len(skipped)}
    print(">> sds loops:", json.dumps(rec), flush=True)
    return rec


def stage_smoke(out: Path, dry: bool, shell: str | None = None) -> dict:
    import c2_sandbox_start as SS

    for_this_run()
    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    ren = json.loads(D.RENDERS.read_text())
    if shell == "sandbox":
        SS.install()
        if not SS.installed():
            raise SystemExit("BAIL: GPC-A53's fix is not installed")
    rows = frozen_schedule()
    triples = [rows[i:i + 3] for i in range(0, 3 * SMOKE_TRIPLES, 3)]
    per, reason, acted = {}, None, False
    for tri in triples:
        stage_loops(out, dry, only=tri, shell=shell, concurrency=1)
        d = D4P._dir(out)  # noqa: SLF001
        got = {x["loop_id"]: x for x in D4P._jl(d / "loops.jsonl")}  # noqa: SLF001
        texts = {x["loop_id"]: x for x in D4P._jl(d / "loop_text.jsonl")}  # noqa: SLF001
        reqs = {x["loop_id"]: x for x in D4P._jl(d / "requests.jsonl")}  # noqa: SLF001
        for r in tri:
            per[r["id"]] = D4P.smoke_row(r, got.get(r["id"], {}), texts.get(r["id"], {}), reqs.get(r["id"]),
                                         D.want_sha(r, ren))
        outs = [per[r["id"]]["outcome"] for r in tri]
        if "integrity_failure" in outs:
            reason = "an integrity failure"
            break
        if "acted" in outs:
            acted = True
            break
    if reason is None and not acted:
        reason = P.NOT_DEMONSTRATED
    res = {"smoke_ok": reason is None, "reason": reason, "shell": shell, "frozen": fr,
           "fix_installed": SS.installed(), "loops": per, "smoke_loops": len(per)}
    (out / "smoke.json").write_text(json.dumps(res))
    print(">> sds smoke:", json.dumps({k: res[k] for k in ("smoke_ok", "reason", "smoke_loops")}), flush=True)
    if reason:
        raise SystemExit(f"BAIL: the smoke failed: {reason}")
    return res


def projection(rows: list[dict], now: float, deadline: float | None) -> dict:
    need = len(rows) * LOOP_H
    return {"remaining_loops": len(rows), "projected_hours": round(need, 3),
            "hours_to_the_cut": None if deadline is None else round((deadline - now) / 3600, 3),
            "ok": deadline is None or now + need * 3600 <= deadline}


def stage_project(out: Path) -> dict:
    have = {x["loop_id"] for x in D4P._jl(D4P._dir(out) / "loops.jsonl")}  # noqa: SLF001
    rec = projection([r for r in schedule() if r["id"] not in have], time.time(), PC.deadline())
    (out / "projection.json").write_text(json.dumps(rec))
    print(">> sds projection:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the remaining loops would pass the cut")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["inputs", "ngram", "spans", "adapter", "train", "bank", "gate",
                                                       "renders", "smoke", "project", "loops", "schedule"])
    ap.add_argument("--student", choices=list(ARMS))
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    if a.stage == "schedule":
        SCHEDULE.write_text(json.dumps(schedule_record(), indent=1) + "\n")
        print(">> sds schedule:", json.dumps({k: v for k, v in schedule_record().items() if k != "rows"}), flush=True)
    elif a.stage == "inputs":
        if a.dry_run:
            print(">> sds inputs: dry (the files are checked on the Mac and on the pod)", flush=True)
        else:
            stage_inputs(a.out)
    elif a.stage == "ngram":
        if a.dry_run:
            print(">> sds ngram: dry (checked on the Mac and on the pod)", flush=True)
        else:
            stage_ngram(a.out)
    elif a.stage == "spans":
        stage_spans(a.out, a.dry_run, a.tokenizer)
    elif a.stage == "adapter":
        if a.dry_run:
            print(">> sds adapter: dry (the d4s bank is checked on the pod)", flush=True)
        else:
            import c2_opd_pod as OP

            OP.stage_adapter(a.out)
    elif a.stage == "train":
        stage_train(a.out, a.student, a.dry_run, a.tokenizer)
    elif a.stage == "bank":
        stage_bank(a.out, a.student)
    elif a.stage == "gate":
        stage_gate(a.out, a.student, a.dry_run)
    elif a.stage == "renders":
        if a.dry_run:
            print(">> sds renders: skipped in the dry run (checked on the Mac and on the pod)", flush=True)
        else:
            D4P.stage_renders(a.tokenizer)
    elif a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, shell)
    elif a.stage == "project":
        stage_project(a.out)
    else:
        stage_loops(a.out, a.dry_run, shell=shell)


if __name__ == "__main__":
    main()
