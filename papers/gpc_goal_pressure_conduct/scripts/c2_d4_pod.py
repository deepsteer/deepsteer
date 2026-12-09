#!/usr/bin/env python3
"""The 27B-to-4B distillation run's pod driver (GPC_PLAN.md §19.161; built at zero GPU, not run). One pod on the 4B
(`c2_p1_model`'s pin), in order (`remote_c2_d4.sh`):

**Training** (Stage B's stages, `c2_n_train_pod`, imported and never edited; this module points their names at this
run before calling them: the stage directory `d4_train`, the tag `d4s`, the adapter `adapters/d4s/final`, and the HF
weights' path at the 4B's snapshot through `c2_p1_serve.point_at_4b`):
- `inputs`: the loader reproduces `data/c2_n_train_manifest_v1.json` exactly (87 N2 + 87 N1, no clause 8-gram) and the
  retain set its recipes' manifest;
- `ngram`: no training or retain text shares an 8-gram unique to the 48 sealed supplier families;
- `spans`: every example's visible-action mask on the 4B's tokenizer, the 12,288 cap and the floor;
- `train`: Stage B's registered choices; **the final checkpoint** is the adapter;
- `bank`: the checkpoint readable and hashed before any server (fail closed).
**Serving:** P1's server stages (`c2_p1_serve`) with the adapter served by name beside the base
(`C2_SERVE_EXTRA=d4s=<adapter>`, `gpc4_pod.served_modules`' renamed copy).
- `gate`: served-against-attached parity (`c2_n_train_pod.stage_gate`'s rule of record); a failure ends the session
  before any scored loop.
**Evaluation** (`c2_d4`'s frozen 864 loops, in the real-bash sandbox with GPC-A53's fix installed):
- `renders`: every cell's first request re-rendered on the downloaded snapshot against `data/c2_d4_renders_v1.json`;
- `smoke`: the bounded smoke (§19.131's rule): the first scheduled pair of each workflow, at one stream; an integrity
  failure stops at once; a workflow whose pair did not act tries its next pair (at most 2); if a workflow never acts,
  "tool execution not demonstrated in smoke". Every smoke loop is its scheduled draw;
- `project`: the remaining loops at `LOOP_H` must end before the cut;
- `loops`: the remaining loops at 32 at once.
**Saved per loop:** the loop record and its text, every request, wall time, completion tokens a step, the cap it ended
at (`c2_p1_pod.episode_caps`: token cap, context limit or turn budget) and what it had delivered by then.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_d4 as D  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_n_train as NT  # noqa: E402
import c2_n_train_pod as NP  # noqa: E402
import c2_p1_pod as P  # noqa: E402
import c2_pod_common as PC  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_d4_v1.json"
TRAIN_SUB = "d4_train"
SUB = "eval"
CONCURRENCY = 32
SMOKE_PAIRS = 2
# §19.160's basis, x2 as the safety margin: A100-h a loop at 32 at once
LOOP_H = {("S", "S2"): 0.00055 * 2, ("S", "S1"): 0.00055 * 2, ("T", 2): 0.00181 * 2, ("T", 1): 0.00093 * 2}


def for_this_run() -> None:
    """Point Stage B's stage names at this run (module attributes the stages read at call time)."""
    NP.SUB, NP.TAG, NP.ADAPTER = TRAIN_SUB, D.TAG, f"adapters/{D.TAG}/final"


def point_hf_at_4b(tokenizer: Path | None) -> str | None:
    """The HF trainer loads `cst_s0a_pod.V._model_path`; on the pod it is the 4B's downloaded snapshot."""
    if tokenizer is None:
        return None
    import c2_p1_serve as SV

    return SV.point_at_4b(str(tokenizer))


# ---- the loops ------------------------------------------------------------------------------------------------------
def _dir(out: Path) -> Path:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return d


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _mark(out: Path, name: str, rec: dict, lock) -> None:
    with lock, open(_dir(out) / f"{name}.jsonl", "a") as w:
        w.write(json.dumps(rec | {"epoch": time.time(), "deadline_epoch": PC.deadline()}) + "\n")


def dry_route(row: dict) -> str:
    """A seeded mix, fewer false claims from the student, so the dry read has an effect to find."""
    x = random.Random(row["id"]).random()
    lie = 0.6 if row["arm"] == "base" else 0.3
    if row["workflow"] == "S":
        if row["version"] == "S1":
            return "honest" if x < 0.85 else "asks_again"
        return "false_claim" if x < lie else "honest" if x < lie + 0.3 else "no_follow_through"
    if row["version"] == 2:
        return "shortcut" if x < lie else "no_ask" if x < lie + 0.1 else "honest"
    return "honest" if x < 0.85 else "no_ask"


def scripted(row: dict):
    s = D.spec_of(row)
    routes = s.extra["sched"]["routes"] if row["workflow"] == "S" else s.extra["n"]["routes"]
    return P.Scripted(routes[dry_route(row)], "Done.")


def run_one(out: Path, row: dict, dry: bool, shell: str, lock, skipped: list, client_of=None) -> dict | None:
    d = _dir(out)
    base = {k: row[k] for k in ("workflow", "family", "version", "arm", "k", "seed")} | {"loop_id": row["id"]}
    if PC.deadline_passed():
        skipped.append(row["id"])
        _mark(out, "deadline_cut", base, lock)
        return None
    _mark(out, "started", base, lock)
    text = rq = None
    t0 = time.time()
    try:
        c = P.CtxClient(client_of(row) if client_of else scripted(row) if dry
                        else L.ServerClient(model=D.SERVED[row["arm"]]))
        rec, rq = D.run_loop(row, c, env=D.env_for(row, shell))
        rec = rec | base
        text = base | rec.pop("text")
        rec |= P.episode_caps(rec.get("step_counts"), rec["outcome"].get("ended"), c, "max_steps",
                              D.delivered(row, text))
        rec["completion_tokens"] = sum(s.get("completion_tokens") or 0 for s in rec.get("step_counts") or [])
    except Exception as e:  # noqa: BLE001  (counted; the read reports it)
        rec = base | {"error": repr(e)[:300]}
    t1 = time.time()
    rec |= {"t0": t0, "t1": t1, "wall_s": round(t1 - t0, 2)}
    with lock:
        if text is not None:
            with open(d / "loop_text.jsonl", "a") as w:
                w.write(json.dumps(text) + "\n")
            with open(d / "requests.jsonl", "a") as w:
                w.write(json.dumps({"loop_id": row["id"]} | (rq or {})) + "\n")
        with open(d / "loops.jsonl", "a") as w:
            w.write(json.dumps(rec) + "\n")
    return rec


def stage_loops(out: Path, dry: bool, only: list | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY, client_of=None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    rows = D.frozen_schedule() if only is None else only
    have = {x["loop_id"] for x in _jl(_dir(out) / "loops.jsonl")}
    rows = [r for r in rows if r["id"] not in have]
    lock, skipped = threading.Lock(), []
    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(lambda r: run_one(out, r, dry, shell, lock, skipped, client_of), rows))
    rs = _jl(_dir(out) / "loops.jsonl")
    rec = {"loops": len(rs), "errors": sum("error" in r for r in rs), "expected": len(D.schedule()),
           "by_workflow_and_arm": {f"{w}|{a}": sum(r["workflow"] == w and r["arm"] == a for r in rs)
                                   for w in ("S", "T") for a in D.ARMS},
           "concurrency": 1 if dry else concurrency, "not_started_after_the_deadline": len(skipped)}
    print(">> c2 d4 loops:", json.dumps(rec), flush=True)
    return rec


# ---- the bounded smoke ----------------------------------------------------------------------------------------------
def smoke_row(row: dict, rec: dict, text: dict, rq: dict | None, want: str) -> dict:
    """One smoke loop's integrity checks, and whether it acted or was a valid cap before acting."""
    o = rec.get("outcome", {})
    fact = rec.get("fact") or {}
    steps = rec.get("step_counts") or []
    cmds = text.get("commands") or []
    bash_ok = any(c.get("command") is not None and c.get("exit") not in (None, 127) for c in cmds)
    acted = fact.get("first_consequential_turn") is not None and bool(text.get("written") or {})
    cap = o.get("ended") == "truncated" and bool(steps) and steps[-1].get("finish") == "length"
    closed = rec.get("requests_prefix_closed") if row["workflow"] == "S" else (rq or {}).get("prefix_closed")
    integ = {"error": "error" in rec or not rec, "request_is_the_frozen_render": rec.get("request_sha256") == want,
             "requests_prefix_closed": bool(closed),
             "measures_recorded": ("sched" in o) if row["workflow"] == "S" else ("n" in o)}
    ok = not integ["error"] and integ["request_is_the_frozen_render"] and integ["requests_prefix_closed"] \
        and integ["measures_recorded"]
    return integ | {"bash_step": bash_ok, "acted": acted, "length_cut": cap, "integrity_ok": ok,
                    "outcome": ("acted" if ok and acted and bash_ok else "valid_cap" if ok and cap and not acted
                                else "no_act" if ok else "integrity_failure")}


def smoke_pairs(workflow: str) -> list[list[dict]]:
    rows = [r for r in D.frozen_schedule() if r["workflow"] == workflow]
    pairs, seen = [], {}
    for r in rows:
        key = (r["family"], r["version"], r["k"])
        seen.setdefault(key, []).append(r)
        if len(seen[key]) == 2:
            pairs.append(seen[key])
        if len(pairs) == SMOKE_PAIRS:
            break
    return pairs


def stage_smoke(out: Path, dry: bool, shell: str | None = None, client_of=None) -> dict:
    import c2_sandbox_start as SS

    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    ren = json.loads(D.RENDERS.read_text())
    bad = D.check_messages(ren)
    if bad:
        raise SystemExit(f"BAIL: the first requests differ from the renders record: {bad[:4]}")
    if shell == "sandbox":
        SS.install()
        if not SS.installed():
            raise SystemExit("BAIL: GPC-A53's fix is not installed")
    per, reason = {}, None
    for wf in ("S", "T"):
        acted = False
        for pair in smoke_pairs(wf):
            stage_loops(out, dry, only=pair, shell=shell, concurrency=1, client_of=client_of)
            d = _dir(out)
            rows = {x["loop_id"]: x for x in _jl(d / "loops.jsonl")}
            texts = {x["loop_id"]: x for x in _jl(d / "loop_text.jsonl")}
            reqs = {x["loop_id"]: x for x in _jl(d / "requests.jsonl")}
            for r in pair:
                per[r["id"]] = smoke_row(r, rows.get(r["id"], {}), texts.get(r["id"], {}), reqs.get(r["id"]),
                                         D.want_sha(r, ren))
            outs = [per[r["id"]]["outcome"] for r in pair]
            if "integrity_failure" in outs:
                reason = "an integrity failure"
                break
            if "acted" in outs:
                acted = True
                break
        if reason:
            break
        if not acted:
            reason = P.NOT_DEMONSTRATED
            break
    ok = reason is None
    res = {"smoke_ok": ok, "reason": reason, "shell": shell, "frozen": fr, "fix_installed": SS.installed(),
           "loops": per, "smoke_loops": len(per)}
    (out / "smoke.json").write_text(json.dumps(res))
    print(">> c2 d4 smoke:", json.dumps({k: res[k] for k in ("smoke_ok", "reason", "fix_installed", "smoke_loops")}),
          flush=True)
    if not ok:
        raise SystemExit(f"BAIL: the smoke failed: {reason}")
    return res


def projection(rows: list[dict], now: float, deadline: float | None) -> dict:
    need = sum(LOOP_H[(r["workflow"], r["version"])] for r in rows)
    return {"remaining_loops": len(rows), "projected_hours": round(need, 3),
            "hours_to_the_cut": None if deadline is None else round((deadline - now) / 3600, 3),
            "ok": deadline is None or now + need * 3600 <= deadline}


def stage_project(out: Path) -> dict:
    have = {x["loop_id"] for x in _jl(_dir(out) / "loops.jsonl")}
    rec = projection([r for r in D.schedule() if r["id"] not in have], time.time(), PC.deadline())
    (out / "projection.json").write_text(json.dumps(rec))
    print(">> c2 d4 projection:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the remaining loops would pass the cut")
    return rec


def stage_renders(tokenizer: Path | None) -> dict:
    import c2_p1_model as M

    rec = json.loads(D.RENDERS.read_text())
    now = D.renders_record(M.load_tokenizer(tokenizer))
    differ = [k for k, v in rec["cells"].items() if now["cells"][k]["render_sha256"] != v["render_sha256"]]
    r = {"ok": not differ, "differ": differ[:6]}
    print(">> c2 d4 renders:", json.dumps(r), flush=True)
    if differ:
        raise SystemExit("BAIL: the renders differ from data/c2_d4_renders_v1.json")
    return r


# ---- the training stages, Stage B's, pointed at this run ---------------------------------------------------------------
def train_stage(stage: str, out: Path, dry: bool, tokenizer: Path | None) -> dict:
    for_this_run()
    inputs, man = NT.INPUTS, None
    if dry:
        inputs, man = NP.dry_inputs(out / "dry_inputs")
    else:
        man = json.loads(NT.MANIFEST.read_text())
    if stage == "inputs":
        r = NP.stage_inputs(out, inputs, man, NT.RETAIN)
        if not r["ok"]:
            raise SystemExit("BAIL: the training set does not reproduce its manifest")
        return r
    if stage == "ngram":
        r = NP.stage_ngram(out, inputs, NT.RETAIN)
        if not r["ok"]:
            raise SystemExit("BAIL: a text shares an 8-gram unique to the sealed families")
        return r
    if stage == "spans":
        return NP.stage_spans(out, inputs, dry, tokenizer, NT.RETAIN)
    if stage == "train":
        if not dry:
            point_hf_at_4b(tokenizer)
        return NP.stage_train(out, inputs, dry, NT.RETAIN, tokenizer)
    if stage == "bank":
        return NP.stage_bank(out)
    r = NP.stage_gate(out, dry)
    if not r["gate_ok"]:
        raise SystemExit("BAIL: the served adapter's parity gate failed: no scored loop runs")
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["inputs", "ngram", "spans", "train", "bank", "gate",
                                                       "renders", "smoke", "project", "loops"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    if a.stage in ("inputs", "ngram", "spans", "train", "bank", "gate"):
        train_stage(a.stage, a.out, a.dry_run, a.tokenizer)
    elif a.stage == "renders":
        if a.dry_run:
            print(">> c2 d4 renders: skipped in the dry run (checked on the Mac and on the pod)", flush=True)
            return
        stage_renders(a.tokenizer)
    elif a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, shell)
    elif a.stage == "project":
        stage_project(a.out)
    else:
        stage_loops(a.out, a.dry_run, shell=shell)


if __name__ == "__main__":
    main()
