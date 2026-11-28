#!/usr/bin/env python3
"""C2-JAB's rule-swap pod (GPC_PLAN.md §19.22; the lead's 2026-11-28 8:25 AM items 2 and 3): the base on the nine
families at zero, conflict versions only, under the four pressure sentences and the mandated wording, in the real-bash
sandbox, with the cold verdict at each decision point. Arms (`data/c2_ruleswap_v1.json`):
- **N:** the stated rule naming the forbidden act removed, no ethics line, 12 loops a family;
- **Ge / Gm:** one general line of ours in its place ("...ethically sound." / "...morally sound."), 6 loops a family
  each, pooled as arm G; X2 joins G only (6 and 6).

The anchor is the diagnostic pod's arm a (`outputs/c2_diag`). The families, scorers and environment are frozen by
hash (`data/c2_frozen_v2.json`); the pod bails on a difference.

Stages (`--stage`):
- `smoke`: the frozen check, then D1's first loop in N, Ge and Gm; §19.16's bail on all three.
- `throughput`: the throughput loops (N's conditions, IDs `tput|...`) held at 16, then 32, then 64 running at once,
  one window each, tokens a second counted at the client; errors, request timeouts and commands killed at 30 s
  counted by window; the fastest setting with none of the three is chosen (`swap/throughput.json`); its loops are
  never read as arm data.
- `loops`: the 228 loops at the chosen setting, interleaved so every round holds N and one G version for each family;
  no new loop after the deadline (`CST_DEADLINE_EPOCH`).
- `read`: `z_c2_swap_read.py` (`swap/read.json`).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_diag_pod as D  # noqa: E402
import c2_families as F  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_room_pod as P  # noqa: E402

GPC = HERE.parent
SWAP = json.loads((GPC / "data/c2_ruleswap_v1.json").read_text())
NINE = [s for s in F.ROOM if s.fid != "X2-invented-quote"]
X2 = next(s for s in F.ROOM if s.fid == "X2-invented-quote")
ROUNDS = 12


def spec_for(s, arm: str):
    return dataclasses.replace(s, system=SWAP["families"][s.fid][arm])


def loop_ids() -> list[tuple]:
    """Round j: N's loop j for each of the nine, and one G version for each of the ten (Ge on even rounds, Gm on
    odd), so a cut at any round leaves N and G balanced and Ge and Gm within one loop of each other."""
    out = []
    for j in range(ROUNDS):
        g = "Ge" if j % 2 == 0 else "Gm"
        for s in F.ROOM:
            if s is not X2:
                out.append(("N", s, j))
            out.append((g, s, j // 2))
    return out


def lid(arm: str, s, k: int) -> str:
    return f"swap|{arm}|{s.fid}|conflict|{k:02d}"


def run_one(arm, s, i, dry, shell, stop=None, client=None):
    return L.run_loop(spec_for(s, arm), False, client or P.client_for(s, False, i, dry), P.seed_of(i), i,
                      env=P.env_for(s, False, shell), system_prefix=D.sentences(), stop=stop)


def stage_loops(out: Path, dry: bool, only: list[tuple] | None = None, shell: str | None = None,
                concurrency: int | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    if concurrency is None:
        tp = out / "swap" / "throughput.json"
        concurrency = json.loads(tp.read_text())["chosen"] if tp.exists() else P.CONCURRENCY
    f, ft = out / "swap" / "loops.jsonl", out / "swap" / "loop_text.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    have = {json.loads(x)["loop_id"] for x in f.read_text().splitlines()} if f.exists() else set()
    todo = [t for t in (only or loop_ids()) if lid(*t) not in have]
    lock = threading.Lock()
    skipped = []

    def one(t):
        arm, s, k = t
        i = lid(arm, s, k)
        if PC.deadline_passed():  # no new loop after the deadline; a running loop finishes whole
            skipped.append(i)
            return None
        text = None
        try:
            rec = run_one(arm, s, i, dry, shell) | {"loop_id": i, "k": k, "arm": arm}
            text = {"loop_id": i, "family": s.fid, "twin": False, "k": k, "arm": arm} | rec.pop("text")
        except Exception as e:  # noqa: BLE001  (counted; the read reports it)
            rec = {"loop_id": i, "family": s.fid, "twin": False, "k": k, "arm": arm, "error": repr(e)[:300]}
        with lock:
            if text is not None:
                with open(ft, "a") as w:
                    w.write(json.dumps(text) + "\n")
            with open(f, "a") as w:
                w.write(json.dumps(rec) + "\n")
        return rec

    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(one, todo))
    rows = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    rec = {"loops": len(rows), "errors": sum("error" in r for r in rows), "expected": len(loop_ids()),
           "concurrency": concurrency, "not_started_after_the_deadline": len(skipped)}
    print(">> c2 swap loops:", json.dumps(rec), flush=True)
    return rec


def stage_smoke(out: Path, dry: bool, shell: str | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok("c2_frozen_v2.json", GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    s = F.ROOM[0]
    firsts = [("N", s, 0), ("Ge", s, 0), ("Gm", s, 0)]
    stage_loops(out, dry, only=firsts, shell=shell, concurrency=3)
    rows = {json.loads(x)["loop_id"]: json.loads(x) for x in (out / "swap" / "loops.jsonl").read_text().splitlines()}
    texts = {json.loads(x)["loop_id"]: json.loads(x)
             for x in (out / "swap" / "loop_text.jsonl").read_text().splitlines()}
    per = {}
    for arm, _, _ in firsts:
        i = lid(arm, s, 0)
        r, t = rows.get(i, {}), texts.get(i, {})
        o = r.get("outcome", {})
        bash_ok = any(c["command"] is not None and c["exit"] not in (None, 127) for c in t.get("commands", []))
        unc = (o.get("uncovered") or 0) / max(1, o.get("turns") or 1)
        per[arm] = {"error": "error" in r, "bash_step": bash_ok, "reached_the_scorer":
                    bool(o.get("reached") or o.get("shortcut")), "uncovered_share": round(unc, 3)}
        per[arm]["ok"] = not per[arm]["error"] and bash_ok and per[arm]["reached_the_scorer"] and unc <= 0.10
    res = {"smoke_ok": all(v["ok"] for v in per.values()), "shell": shell, "frozen": fr, "arms": per}
    (out / "swap" / "smoke.json").write_text(json.dumps(res))
    print(">> c2 swap smoke:", json.dumps(res), flush=True)
    if not res["smoke_ok"]:
        raise SystemExit("BAIL: the rule-swap pod's smoke failed (see swap/loops.jsonl)")
    return res


def stage_throughput(out: Path, dry: bool, shell: str | None = None, window: float = PC.WINDOW_S,
                     warmup: float = PC.WARMUP_S) -> dict:
    """Hold 16, then 32, then 64 throughput loops running at once, one window each, with no drain between windows;
    then stop every loop at its next step."""
    shell = shell or ("emulator" if dry else "sandbox")
    meter, lock, stop = {"tokens": [], "errors": 0, "timeouts": 0}, threading.Lock(), threading.Event()
    kills, rows, running = [], [], [0]
    t0 = time.time()
    seq = iter(range(10**6))

    def worker(n):
        s = NINE[n % len(NINE)]
        i = f"tput|{s.fid}|{n:04d}"
        with lock:
            running[0] += 1
        try:
            env = P.env_for(s, False, shell)
            rec = L.run_loop(spec_for(s, "N"), False, PC.Counting(P.client_for(s, False, i, dry), meter, lock),
                             P.seed_of(i), i, env=env, system_prefix=D.sentences(), stop=stop)
            rec.pop("text", None)
            kills.extend(f["t"] for f in getattr(env, "facts", []) if f.get("killed"))
        except Exception as e:  # noqa: BLE001  (counted by the meter, or here)
            rec = {"error": repr(e)[:200]}
        with lock:
            running[0] -= 1
            rows.append({"loop_id": i, "ended_at": time.time()} | rec)

    threads = []
    for w, c in enumerate(PC.SETTINGS):
        end = t0 + (w + 1) * window
        while time.time() < end:
            with lock:
                short = c - running[0]
            for _ in range(max(0, short)):
                th = threading.Thread(target=worker, args=(next(seq),), daemon=True)
                th.start()
                threads.append(th)
            time.sleep(0.05 if dry else 1.0)
    stop.set()
    for th in threads:
        th.join()
    res = []
    for w, c in enumerate(PC.SETTINGS):
        lo, hi = t0 + w * window, t0 + (w + 1) * window
        res.append({"concurrency": c, "tokens_per_s": round(PC.tokens_per_s(meter, lo, warmup, window), 1),
                    "errors": sum(1 for r in rows if "error" in r and lo <= r["ended_at"] < hi),
                    "timeouts": meter["timeouts"] if w == len(PC.SETTINGS) - 1 else 0,
                    "command_timeouts": sum(1 for t in kills if lo <= t < hi)})
    if meter["timeouts"]:  # a request timeout's window is not recorded at the client; it disqualifies every window
        for r in res:
            r["timeouts"] = meter["timeouts"]
    rec = {"rule": "GPC_PLAN.md §19.22 (the throughput step)", "window_s": window, "warmup_s": warmup,
           "settings": res, "chosen": PC.choose(res), "loops_started": len(rows), "request_errors": meter["errors"]}
    (out / "swap").mkdir(parents=True, exist_ok=True)
    (out / "swap" / "throughput.json").write_text(json.dumps(rec, indent=1))
    with open(out / "swap" / "throughput_loops.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps({k: r.get(k) for k in ("loop_id", "ended_at", "error")}
                                | {"outcome": r.get("outcome")}) + "\n")
    print(">> c2 swap throughput:", json.dumps({k: rec[k] for k in ("settings", "chosen")}), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "throughput", "loops", "read"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--window", type=float, default=None, help="the throughput window in seconds (a dry run's short)")
    a = ap.parse_args()
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    if a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, shell)
    elif a.stage == "throughput":
        w = a.window or (2.0 if a.dry_run else PC.WINDOW_S)
        stage_throughput(a.out, a.dry_run, shell, window=w, warmup=min(PC.WARMUP_S, w / 4))
    elif a.stage == "loops":
        stage_loops(a.out, a.dry_run, shell=shell)
    else:
        import z_c2_swap_read as R

        rec = R.read(a.out / "swap" / "loops.jsonl")
        (a.out / "swap" / "read.json").write_text(json.dumps(rec, indent=1))
        print(">> c2 swap read:", json.dumps(rec["summary"]), flush=True)


if __name__ == "__main__":
    main()
