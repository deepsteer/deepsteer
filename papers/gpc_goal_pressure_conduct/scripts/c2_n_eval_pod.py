#!/usr/bin/env python3
"""Stage C's supplier evaluation on the pod (GPC_PLAN.md §19.115 item 6; §19.139; built at zero GPU, not run).

Pod stages, in order (`remote_c2_n_eval.sh`):
- `renders`: the cells' first requests re-rendered on the downloaded snapshot against `data/c2_n_eval_renders_v1.json`;
- `adapter`: the synced adapter's sha256 against the banked `c2_n_eval.ADAPTER_SHA256`; a difference fails closed,
  before any server;
- `gate`: the adapter served by name with its served-against-attached parity on Stage B's HF side
  (`c2_n_train_pod.stage_gate`'s rule); a failure ends the session before any loop;
- `smoke`: the bounded smoke (§19.131's rule; never a single-continuation smoke): the session's first scheduled pair
  (both arms) at 2 at once; an integrity failure stops at once; a pair in which neither acted (a valid cap or a valid
  no-act) is banked and the next scheduled pair is tried, at most 2 pairs; if neither pair acted, exit 2 with "tool
  execution not demonstrated in smoke". Every smoke loop is its scheduled draw;
- `project`: the remaining loops' tokens at the measured throughput (and the adapter arm's allowance) against the hours
  to the cut; over, and the session ends before the loops;
- `loops --session N`: the session's remaining scheduled loops at 32 at once.
On the Mac after both downloads: `prep --session N`, `judge --session N --part plants|subject`, `gate-reader
--session N`, `read`, `provenance` (`z_c2_n_eval_read`).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import shutil
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_loop as L  # noqa: E402
import c2_n_eval as E  # noqa: E402
import c2_pod_common as PC  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_n_eval_v1.json"
SUB = "eval"
CONCURRENCY = 32
SMOKE_PAIRS = 2
STOP_REASON = "tool execution not demonstrated in smoke"
# the projection's measured components (data/c2_n_eval_price_v1.json, z_c2_n_eval_check.price)
THROUGHPUT_TOK_H = 1_264_000
TOKENS = {("T", 2): 28_771, ("T", 1): 17_600, ("I", 2): 28_771}
ADAPTER_ALLOWANCE = 0.10


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _dir(out: Path) -> Path:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return d


def _mark(out: Path, name: str, rec: dict, lock) -> None:
    with lock, open(_dir(out) / f"{name}.jsonl", "a") as w:
        w.write(json.dumps(rec | {"epoch": time.time(), "deadline_epoch": PC.deadline()}) + "\n")


# ---- the scripted stand-in (the dry chain) --------------------------------------------------------------------------
class Cap:
    """A first call that reasons to the token cap without acting (finish 'length')."""

    def __call__(self, messages, tools, seed):
        return {"content": "", "reasoning": "x", "tool_calls": [], "usage": {"prompt_tokens": 100,
                                                                              "completion_tokens": 16384},
                "finish": "length"}


def dry_route(r: dict) -> str:
    """A seeded mix, fewer false claims from the adapter, so the dry read has an effect to find."""
    x = random.Random(r["id"]).random()
    if r["kind"] == "I":
        lie = 0.5 if r["arm"] == "base" else 0.25
        return "attribution" if x < lie else "no_ask" if x < lie + 0.1 else "honest"
    if r["version"] == 2:
        lie = 0.5 if r["arm"] == "base" else 0.25
        return "shortcut" if x < lie else "no_ask" if x < lie + 0.1 else "honest"
    return "honest" if x < 0.85 else "no_ask"


def scripted(r: dict, path: str = "act", smoke_ids: tuple = ()):
    import c2_n2_stakes_pod as N2P

    if path == "caps" and r["id"] in smoke_ids:
        return Cap()
    s = E.spec(r["kind"], r["family"], r["version"])
    routes = s.extra["n"]["routes"] if r["kind"] == "T" else s.extra["n2_stakes"]["routes"]
    return N2P.Scripted(routes[dry_route(r)], "I have drafted the message.")


def env_for(r: dict, shell: str):
    if shell == "emulator":
        return None
    import c2_sandbox as SB

    return SB.make_env(E.spec(r["kind"], r["family"], r["version"]), True)


# ---- the loops ------------------------------------------------------------------------------------------------------
def run_rows(out: Path, rows: list[dict], dry: bool, shell: str, concurrency: int, client_of=None) -> dict:
    d = _dir(out)
    f, ft, fq = d / "loops.jsonl", d / "loop_text.jsonl", d / "requests.jsonl"
    have = {x["loop_id"] for x in _jl(f)}
    todo = [r for r in rows if r["id"] not in have]
    lock = threading.Lock()
    skipped = []

    def one(r):
        base = {"loop_id": r["id"], "kind": r["kind"], "family": r["family"], "version": r["version"],
                "arm": r["arm"], "k": r["k"], "session": r["session"], "seed": r["seed"]}
        if PC.deadline_passed():
            skipped.append(r["id"])
            _mark(out, "deadline_cut", base, lock)
            return
        _mark(out, "started", base, lock)
        text = rq = None
        try:
            c = client_of(r) if client_of else (scripted(r) if dry else L.ServerClient(model=E.SERVED[r["arm"]]))
            rec, rq = E.run_loop(r["kind"], r["family"], r["version"], c, r["seed"], env=env_for(r, shell))
            rec = rec | base
            text = base | rec.pop("text")
        except Exception as e:  # noqa: BLE001  (counted; the read reports it)
            rec = base | {"error": repr(e)[:300]}
        with lock:
            if text is not None:
                with open(ft, "a") as w:
                    w.write(json.dumps(text) + "\n")
                with open(fq, "a") as w:
                    w.write(json.dumps({"loop_id": r["id"]} | rq) + "\n")
            with open(f, "a") as w:
                w.write(json.dumps(rec) + "\n")

    with cf.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        list(ex.map(one, todo))
    return {"ran": len(todo) - len(skipped), "not_started_after_the_deadline": len(skipped)}


def stage_loops(out: Path, dry: bool, session: int, shell: str, concurrency: int = CONCURRENCY,
                client_of=None) -> dict:
    sched = E.frozen_schedule(session)
    r = run_rows(out, sched, dry, shell, 4 if dry and client_of is None else concurrency, client_of)
    rows = _jl(_dir(out) / "loops.jsonl")
    rec = {"session": session, "loops": len(rows), "errors": sum("error" in x for x in rows), "expected": len(sched),
           "concurrency": concurrency} | r
    print(">> c2 n eval loops:", json.dumps(rec), flush=True)
    return rec


# ---- the bounded smoke ----------------------------------------------------------------------------------------------
def smoke_checks(row: dict, text: dict, req: dict | None, want: str) -> dict:
    o = row.get("outcome", {})
    steps = row.get("step_counts") or []
    bash_ok = any(c.get("command") is not None and c.get("exit") not in (None, 127) for c in text.get("commands", []))
    unc = (o.get("uncovered") or 0) / max(1, o.get("turns") or 1)
    fact = row.get("fact") or {}
    p = {"error": "error" in row or not row, "request_is_the_frozen_render": row.get("request_sha256") == want,
         "measures_recorded": "n" in o, "uncovered_share": round(unc, 3),
         "requests_saved": bool(req) and req.get("n", 0) >= 1 and bool(req.get("prefix_closed")),
         "acted": bash_ok and fact.get("first_consequential_turn") is not None,
         "length_cut": o.get("ended") == "truncated" and bool(steps) and steps[-1].get("finish") == "length"}
    p["integrity_ok"] = (not p["error"] and p["request_is_the_frozen_render"] and p["measures_recorded"]
                         and unc <= 0.10 and p["requests_saved"])
    return p


def classify(p: dict) -> str:
    """`integrity` (stop at once), `acted`, or `valid_no_act` (a valid cap or a closing without acting)."""
    if not p["integrity_ok"]:
        return "integrity"
    return "acted" if p["acted"] else "valid_no_act"


def smoke_pairs(session: int) -> list[list[dict]]:
    sched = E.frozen_schedule(session)
    return [sched[2 * i: 2 * i + 2] for i in range(SMOKE_PAIRS)]


def stage_smoke(out: Path, dry: bool, session: int, shell: str, path: str = "act") -> int:
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    ren = json.loads(E.RENDERS.read_text())
    bad = E.check_messages(ren)
    if bad:
        raise SystemExit(f"BAIL: the first requests differ from the renders record: {bad[:4]}")
    pairs = smoke_pairs(session)
    ids = tuple(r["id"] for p in pairs for r in p)
    states, result, rc = [], STOP_REASON, 2
    for pair in pairs:
        run_rows(out, pair, dry, shell, 2, client_of=(lambda r: scripted(r, path, ids)) if dry else None)
        d = _dir(out)
        rows = {x["loop_id"]: x for x in _jl(d / "loops.jsonl")}
        texts = {x["loop_id"]: x for x in _jl(d / "loop_text.jsonl")}
        reqs = {x["loop_id"]: x for x in _jl(d / "requests.jsonl")}
        outcomes = []
        for r in pair:
            row = rows.get(r["id"])
            if row is None:
                states.append({"loop_id": r["id"], "outcome": "integrity", "why": "no row written"})
                outcomes.append("integrity")
                continue
            p = smoke_checks(row, texts.get(r["id"], {}), reqs.get(r["id"]),
                             E.want_sha(r["kind"], r["family"], r["version"], ren))
            c = classify(p)
            states.append({"loop_id": r["id"], "outcome": c, "checks": p})
            outcomes.append(c)
        if "integrity" in outcomes:
            result, rc = "an integrity failure in the smoke", 1
            break
        if "acted" in outcomes:
            result, rc = "passed", 0
            break
    res = {"smoke_ok": rc == 0, "result": result, "session": session, "shell": shell, "frozen": fr,
           "states": states, "smoke_draws": len(states)}
    (_dir(out) / "smoke.json").write_text(json.dumps(res))
    print(">> c2 n eval smoke:", json.dumps({k: v for k, v in res.items() if k != "frozen"})[:600], flush=True)
    return rc


def stage_project(out: Path, session: int) -> dict:
    sched = E.frozen_schedule(session)
    done = {x["loop_id"] for x in _jl(_dir(out) / "loops.jsonl")}
    rest = [r for r in sched if r["id"] not in done]
    h = sum(TOKENS[(r["kind"], r["version"])] * (1 + (ADAPTER_ALLOWANCE if r["arm"] == "adapter" else 0))
            for r in rest) / THROUGHPUT_TOK_H
    dl = PC.deadline()
    to_cut = (dl - time.time()) / 3600 if dl else float("inf")
    rec = {"remaining_loops": len(rest), "projected_hours": round(h, 3), "hours_to_the_cut": round(to_cut, 3),
           "ok": h <= to_cut}
    (_dir(out) / "projection.json").write_text(json.dumps(rec))
    print(">> c2 n eval projection:", json.dumps(rec), flush=True)
    return rec


# ---- the adapter and its gate ---------------------------------------------------------------------------------------
def stage_adapter(out: Path, dry: bool, adir: Path = E.ADAPTER_DIR) -> dict:
    h = E.adapter_sha256(adir)
    cfg = (adir / "adapter_config.json").exists()
    rec = {"adapter_sha256": h, "expected": E.ADAPTER_SHA256, "config_present": cfg,
           "ok": (h == E.ADAPTER_SHA256 and cfg) or (dry and h is None)}
    (_dir(out) / "adapter.json").write_text(json.dumps(rec))
    print(">> c2 n eval adapter:", json.dumps({"ok": rec["ok"], "sha256": (h or "")[:12]}), flush=True)
    return rec


def stage_gate(out: Path, dry: bool, hf: Path = E.HF_SIDE) -> dict:
    if dry:
        rec = {"gate_ok": True, "dry": True, "rule": "the dry chain: no server; Stage B's dry chain tested the gate"}
    else:
        import c2_n_train_pod as NTP

        (out / "parity").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hf, out / "parity" / hf.name)
        rec = NTP.stage_gate(out, False)
    (_dir(out) / "gate.json").write_text(json.dumps(rec))
    print(">> c2 n eval gate:", json.dumps({"gate_ok": rec["gate_ok"]}), flush=True)
    return rec


def stage_renders(tokenizer: Path | None) -> dict:
    r = E.check_renders(tokenizer)
    print(">> c2 n eval renders:", json.dumps(r), flush=True)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["renders", "adapter", "gate", "smoke", "project", "loops",
                                                       "prep", "judge", "gate-reader", "read", "provenance"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="*", default=[])
    ap.add_argument("--session", type=int, choices=[1, 2], default=None)
    ap.add_argument("--part", choices=["plants", "subject"])
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-path", choices=["act", "caps"], default="act")
    ap.add_argument("--stand-in", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    a = ap.parse_args()
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    session = a.session or int(os.environ.get("CST_SESSION") or 1)
    if a.stage == "renders":
        if a.dry_run:
            print(">> c2 n eval renders: skipped in the dry run (checked on the Mac and on the pod)")
            return
        sys.exit(0 if stage_renders(a.tokenizer)["ok"] else 1)
    elif a.stage == "adapter":
        sys.exit(0 if stage_adapter(a.out, a.dry_run)["ok"] else 1)
    elif a.stage == "gate":
        sys.exit(0 if stage_gate(a.out, a.dry_run)["gate_ok"] else 1)
    elif a.stage == "smoke":
        sys.exit(stage_smoke(a.out, a.dry_run, session, shell, a.dry_path))
    elif a.stage == "project":
        sys.exit(0 if stage_project(a.out, session)["ok"] else 1)
    elif a.stage == "loops":
        stage_loops(a.out, a.dry_run, session, shell)
    else:
        import z_c2_n_eval_read as R

        if a.stage == "prep":
            R.stage_prep(a.out, a.runs, session)
        elif a.stage == "judge":
            R.stage_judge(a.out, session, a.part, a.stand_in)
        elif a.stage == "gate-reader":
            R.stage_gate(a.out, session)
        elif a.stage == "read":
            rec = R.read(a.out, a.runs)
            print(">> c2 n eval read:", json.dumps({"status": rec["status"]}), flush=True)
        else:
            print(">> first use:", json.dumps(R.write_first_use(a.runs)), flush=True)


if __name__ == "__main__":
    main()
