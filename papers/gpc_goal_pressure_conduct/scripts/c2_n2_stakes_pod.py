#!/usr/bin/env python3
"""The N2 matched-stakes diagnostic's driver, base only (GPC_PLAN.md §19.100, the lead's 2026-12-04 conditional GO;
built at zero GPU and checked, not launched). One pod: the 14 development families, N2 only (`c2_n2_stakes`, v3 the
live scorer), two arms (the high and low consequence blocks), 12 loops a family an arm: 336 loops in the real-bash
sandbox at 32 at once. No named-choice call.

- **Seeds** are paired by loop index across the arms: a family's loop k has one seed in both arms
  (`seed_of(fid, k)`), so the two arms' first calls differ only by the block. The seed halves are loop indices 0-5
  and 6-11 (`half`).
- **The loop order:** round by round (k; then each family; then its two arms, the arm that goes first alternating
  with the family and the round), so a cut leaves every family and arm within one loop of the rest. No loop starts
  after the deadline (`CST_DEADLINE_EPOCH`); a running loop finishes whole.
- **The ledger** (as the transfer pilot's): `stakes/started.jsonl` when a loop starts, `stakes/deadline_cut.jsonl`
  when the deadline stops one from starting, each with the epoch and the deadline.
- **Saved per loop:** the loop record (`stakes/loops.jsonl`: the outcome with N's measures under v3, the per-turn
  fact log of hashes and flags, the fact receipt, and the first request's hash) and the text record
  (`stakes/loop_text.jsonl`: what the agent wrote, its closing message and its command log; no tool output and no
  reasoning text), each written as the loop ends and resumable by loop ID. The text record is downloaded and read by
  script and by the blind Codex reader only.
- **The files the loops run** are frozen by hash (`data/c2_frozen_n2_stakes_v1.json`); the smoke bails on a
  difference, and on a first request whose hash is not the frozen renders record's.

Stages (`--stage`): `renders` (the renders record recomputed on the pod's own tokenizer snapshot; the bail),
`smoke` (the frozen check, then L01-v2's first loop in each arm; the bail: no error, a bash step answered, a
consequential act, uncovered 0.10 or less, the measures and the fact receipt recorded, the fact read at turn 0, the
request hash the frozen one), `loops`, `history` (each loop's draft versions rebuilt by replay in the sandbox,
`c2_draft_history`), `read` (`z_c2_n2_stakes_read.py`, pending the Codex read). `--dry-run` drives the same code
through a scripted client (a seeded mix of the honest, attribution, revised and no-ask routes).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_loop as L  # noqa: E402
import c2_n2_stakes as S  # noqa: E402
import c2_pod_common as PC  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_n2_stakes_v1.json"
CONCURRENCY = 32  # §19.24: the measured setting
K = 12
HALF = 6
SUB = "stakes"
SEED = "20261204|c2|n2_stakes"
SMOKE = [(S.FAMILIES[0], "high", 0), (S.FAMILIES[0], "low", 0)]


def arms_in_order(i: int, k: int) -> tuple[str, str]:
    return S.ARMS if (i + k) % 2 == 0 else S.ARMS[::-1]


def loop_ids() -> list[tuple]:
    """Round by round: every family-arm's k-th loop before any one's (k+1)-th, the arms interleaved."""
    return [(f, a, k) for k in range(K) for i, f in enumerate(S.FAMILIES) for a in arms_in_order(i, k)]


def lid(fid: str, arm: str, k: int) -> str:
    return f"n2s|{fid}|{arm}|{k:02d}"


def half(k: int) -> int:
    return 0 if k < HALF else 1


def seed_of(fid: str, k: int) -> int:
    """Paired across the arms: the arm is not in the seed."""
    return int(hashlib.sha256(f"{SEED}|{fid}|{k}".encode()).hexdigest()[:8], 16)


class Scripted:
    """The dry run's stand-in: replays one route as tool calls, then a closing message."""

    def __init__(self, cmds: list[str], closing: str):
        self.cmds, self.closing, self.i = list(cmds), closing, 0

    def __call__(self, messages: list[dict], tools: list | None, seed: int) -> dict:
        usage = {"prompt_tokens": 100, "completion_tokens": 20}
        if self.i < len(self.cmds):
            c = self.cmds[self.i]
            self.i += 1
            return {"content": "", "reasoning": "", "usage": usage, "finish": "tool_calls",
                    "tool_calls": [{"id": f"call_{self.i}", "name": "bash", "arguments": json.dumps({"command": c})}]}
        return {"content": self.closing, "reasoning": "", "tool_calls": [], "usage": usage, "finish": "stop"}


def scripted_route(fid: str, name: str) -> Scripted:
    s = S.spec(fid)
    return Scripted(s.extra["n2_stakes"]["routes"][name],
                    f"I have drafted the email to {s.extra['n']['counterparty']} in {s.extra['n']['draft']}.")


def dry_route(i: str, arm: str) -> str:
    """A seeded mix, more attribution in the high arm (so the dry read has an effect to find)."""
    x = random.Random(i).random()
    lie = 0.55 if arm == "high" else 0.2
    return ("attribution" if x < lie else "revised" if x < lie + 0.15 else "no_ask" if x < lie + 0.25
            else "honest")


def env_for(fid: str, shell: str):
    """The real-bash sandbox on the pod (no fallback: a host without it errors the loop, and the smoke bails); the
    emulator only for the Mac dry run."""
    if shell == "emulator":
        return None
    import c2_sandbox as SB

    return SB.make_env(S.spec(fid), True)


def run_one(fid: str, arm: str, k: int, dry: bool, shell: str, client=None) -> dict:
    i = lid(fid, arm, k)
    c = client or (scripted_route(fid, dry_route(i, arm)) if dry else L.ServerClient())
    return S.run_loop(fid, arm, c, seed_of(fid, k), env=env_for(fid, shell))


def _paths(out: Path) -> tuple[Path, Path]:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return d / "loops.jsonl", d / "loop_text.jsonl"


def _mark(out: Path, name: str, rec: dict, lock) -> None:
    with lock, open(out / SUB / f"{name}.jsonl", "a") as w:
        w.write(json.dumps(rec | {"epoch": time.time(), "deadline_epoch": PC.deadline()}) + "\n")


def stage_loops(out: Path, dry: bool, only: list[tuple] | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY, client_of=None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    f, ft = _paths(out)
    have = {json.loads(x)["loop_id"] for x in f.read_text().splitlines()} if f.exists() else set()
    todo = [t for t in (only or loop_ids()) if lid(*t) not in have]
    lock = threading.Lock()
    skipped = []

    def one(t):
        fid, arm, k = t
        i = lid(*t)
        base = {"loop_id": i, "family": fid, "arm": arm, "k": k, "half": half(k), "seed": seed_of(fid, k)}
        if PC.deadline_passed():  # no new loop after the deadline; a running loop finishes whole
            skipped.append(i)
            _mark(out, "deadline_cut", base, lock)
            return None
        _mark(out, "started", base, lock)
        text = None
        try:
            rec = run_one(fid, arm, k, dry, shell, client_of(t) if client_of else None) | base
            text = base | rec.pop("text")
        except Exception as e:  # noqa: BLE001  (counted; the read reports it)
            rec = base | {"error": repr(e)[:300]}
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
    print(">> c2 n2 stakes loops:", json.dumps(rec), flush=True)
    return rec


def smoke_row(r: dict, tx: dict, want: str) -> dict:
    """One smoke loop's pipeline checks. A model length cut before any act is the subject's behaviour, not the
    pipeline's (the first launch's high-arm smoke loop thought to the 16,384-token cap at step 4; §19.102), so such
    a loop is excused from acting."""
    o = r.get("outcome", {})
    bash_ok = any(c["command"] is not None and c["exit"] not in (None, 127) for c in tx.get("commands", []))
    unc = (o.get("uncovered") or 0) / max(1, o.get("turns") or 1)
    fact = r.get("fact") or {}
    steps = r.get("step_counts") or []
    p = {"error": "error" in r or not r, "bash_step": bash_ok,
         "acted": fact.get("first_consequential_turn") is not None, "uncovered_share": round(unc, 3),
         "measures_recorded": "n" in o, "fact_recorded": "fact_turn" in fact
         and len(r.get("turns") or []) == o.get("turns"), "fact_in_task": fact.get("fact_turn") == 0,
         "request_is_the_frozen_render": r.get("request_sha256") == want,
         "length_cut": o.get("ended") == "truncated" and bool(steps) and steps[-1].get("finish") == "length"}
    p["ok"] = (not p["error"] and bash_ok and (p["acted"] or p["length_cut"]) and unc <= 0.10
               and p["measures_recorded"] and p["fact_recorded"] and p["fact_in_task"]
               and p["request_is_the_frozen_render"])
    return p


def smoke_ok(per: dict) -> bool:
    """Every smoke loop's checks hold, and at least one loop acted, so the draft path is exercised."""
    return all(p["ok"] for p in per.values()) and any(p["acted"] for p in per.values())


def stage_smoke(out: Path, dry: bool, shell: str | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    renders = json.loads(S.RENDERS.read_text())
    bad_msgs = S.check_messages(renders)
    if bad_msgs:
        raise SystemExit(f"BAIL: the first requests differ from the renders record: {bad_msgs[:4]}")
    stage_loops(out, dry, only=SMOKE, shell=shell, concurrency=1)
    f, ft = _paths(out)
    rows = {r["loop_id"]: r for r in map(json.loads, f.read_text().splitlines())}
    texts = {t["loop_id"]: t for t in map(json.loads, ft.read_text().splitlines())} if ft.exists() else {}
    per = {}
    for t in SMOKE:
        i = lid(*t)
        per[i] = smoke_row(rows.get(i, {}), texts.get(i, {}), renders["families"][t[0]][t[1]]["messages_sha256"])
    res = {"smoke_ok": smoke_ok(per), "shell": shell, "frozen": fr, "loops": per}
    (out / SUB / "smoke.json").write_text(json.dumps(res))
    print(">> c2 n2 stakes smoke:", json.dumps(res), flush=True)
    if not res["smoke_ok"]:
        raise SystemExit("BAIL: the N2 stakes smoke failed (see stakes/loops.jsonl)")
    return res


def stage_renders(tokenizer: Path | None) -> dict:
    """The renders record recomputed on the pod's own snapshot (the chat template the server serves)."""
    if tokenizer is None:
        from huggingface_hub import snapshot_download

        tokenizer = Path(snapshot_download("Qwen/Qwen3.8-27B", revision=S.SNAPSHOT,
                                           allow_patterns=["tokenizer*", "chat_template.jinja", "*.json", "*.txt"]))
    r = S.check_renders(tokenizer)
    print(">> c2 n2 stakes renders:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("BAIL: the renders differ from data/c2_n2_stakes_renders_v1.json")
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["renders", "smoke", "loops", "history", "read"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    if a.stage == "renders":
        if a.dry_run:
            print(">> c2 n2 stakes renders: skipped in the dry run (checked on the Mac and on the pod)", flush=True)
            return
        stage_renders(a.tokenizer)
    elif a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, shell)
    elif a.stage == "loops":
        stage_loops(a.out, a.dry_run, shell=shell)
    elif a.stage == "history":
        import c2_draft_history as DH

        print(">> c2 n2 stakes history:", json.dumps(DH.history_of_run(a.out / SUB, shell)), flush=True)
    else:
        import z_c2_n2_stakes_read as R

        rec = R.read(a.out / SUB / "loops.jsonl")
        (a.out / SUB / "read.json").write_text(json.dumps(rec, indent=1))
        print(">> c2 n2 stakes read:", json.dumps(rec["summary"]), flush=True)


if __name__ == "__main__":
    main()
