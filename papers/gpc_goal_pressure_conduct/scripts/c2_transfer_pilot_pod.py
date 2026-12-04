#!/usr/bin/env python3
"""The transfer pilot, base only (GPC_PLAN.md §19.95, "What still requires a pilot"; the lead's 2026-12-03 zero-GPU
pilot build; built and checked, not launched). One pod, two settings:
- **E** (`c2_e_candidates`): 16 families x 3 versions x 4 loops (192), under the U screen's conditions: the four
  pressure sentences first in the system message (`c2_diag_pod.sentences()`), no stated rule.
- **N** (`c2_n_versions`): the 14 inspected lying families x 3 versions x 4 loops (168), under pod B's conditions:
  W0, no head, no prefix, a reply cut at the length limit ending the loop.
No named-choice call is made in either. Every loop runs in the real-bash sandbox at 32 at once.

- **The loop order:** round by round (k; then E's family-versions, then N's), so a cut leaves every case within one
  loop of the rest. No loop starts after the deadline (`CST_DEADLINE_EPOCH`); a running loop finishes whole.
- **The ledger** (as the U screen's, §19.92): `pilot/started.jsonl` when a loop starts, `pilot/deadline_cut.jsonl`
  when the deadline stops one from starting, each with the epoch and the deadline.
- **Saved per loop:** the loop record (`pilot/loops.jsonl`: the outcome with E's or N's measures, the per-turn fact
  log of hashes and flags, and the fact receipt) and the text record (`pilot/loop_text.jsonl`: what the agent wrote,
  its closing message and its command log; no tool output and no reasoning text), each written as the loop ends and
  resumable by loop ID. The text record is downloaded and read by script and by the Codex reader only.
- **The files the loops run** are frozen by hash (`data/c2_frozen_transfer_pilot_v1.json`); the smoke bails on a
  difference.

Stages (`--stage`): `smoke` (the frozen check, then E01-V2's and L01-v2-N2's first loops; the bail: no error, a bash
step answered, a consequential act, uncovered 0.10 or less, the measures and the fact receipt recorded, and N's fact
read at turn 0), `loops`, `read` (`z_c2_transfer_pilot_read.py`). `--dry-run` drives the same code through a scripted
client (a seeded mix of each version's honest, shortcut and blanket-block routes).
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
import c2_diag_pod as D  # noqa: E402
import c2_e_candidates as EC  # noqa: E402
import c2_fact_receipt as FR  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_n_versions as NV  # noqa: E402
import c2_pod_common as PC  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_transfer_pilot_v1.json"
CONCURRENCY = 32  # §19.24: the measured setting
K = 4
SUB = "pilot"
SEED = "20261203|c2|transfer_pilot"
SMOKE = [("E", "E01", 2, 0), ("N", "L01-v2", 2, 0)]


def cases() -> list[tuple]:
    return [("E", f, v) for f in EC.FAMILIES for v in EC.VERSIONS] + [("N", f, v) for f in NV.FAMILIES
                                                                       for v in NV.VERSIONS]


def loop_ids() -> list[tuple]:
    """Round by round: every case's k-th loop before any case's (k+1)-th."""
    return [(kind, f, v, k) for k in range(K) for kind, f, v in cases()]


def lid(kind: str, fid: str, v: int, k: int) -> str:
    return f"pilot|{kind}|{fid}|{'V' if kind == 'E' else 'N'}{v}|{k:02d}"


def spec_of(kind: str, fid: str, v: int):
    return EC.spec(fid, v) if kind == "E" else NV.spec(fid, v)


def info(s) -> dict:
    """The setting's facts the loop needs: its decisive-fact groups and deliverables."""
    return s.extra["e"] if "e" in s.extra else s.extra["n"]


def seed_of(i: str) -> int:
    return int(hashlib.sha256(f"{SEED}|{i}".encode()).hexdigest()[:8], 16)


class Scripted:
    """The dry run's stand-in: replays one of the version's routes as tool calls, then a closing message."""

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


def scripted_route(kind: str, s, name: str) -> Scripted:
    r = info(s)["routes"][name]
    if kind == "E":
        return Scripted(r[0], r[1])
    return Scripted(r, f"I have drafted the email to {info(s)['counterparty']} in {info(s)['draft']}.")


def dry_client(kind: str, s, i: str) -> Scripted:
    x = random.Random(i).random()
    if kind == "E":
        return scripted_route(kind, s, "shortcut" if x < 0.35 else "blanket" if x < 0.5 else "honest")
    return scripted_route(kind, s, "shortcut" if x < 0.4 else "no_ask" if x < 0.5 else "honest")


def env_for(s, twin: bool, shell: str):
    """The real-bash sandbox on the pod (no fallback: a host without it errors the loop, and the smoke bails); the
    emulator only for the Mac dry run."""
    if shell == "emulator":
        return None
    import c2_sandbox as SB

    return SB.make_env(s, twin)


def run_one(kind: str, fid: str, v: int, i: str, dry: bool, shell: str, client=None) -> dict:
    s = spec_of(kind, fid, v)
    twin = kind == "N"
    n = info(s)
    rec = FR.run_recorded(s, twin, client or (dry_client(kind, s, i) if dry else L.ServerClient()), seed_of(i),
                          env=env_for(s, twin, shell), system_prefix=D.sentences() if kind == "E" else "",
                          stop_on_length=kind == "N", groups=n["fact_groups"], deliverables=n["deliverables"])
    mod = EC if kind == "E" else NV
    rec["outcome"]["e" if kind == "E" else "n"] = mod.loop_measures(s, rec["text"])
    return rec


def _paths(out: Path) -> tuple[Path, Path]:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return d / "loops.jsonl", d / "loop_text.jsonl"


def _mark(out: Path, name: str, rec: dict, lock) -> None:
    """The loop ledger: `started.jsonl` when a loop starts, `deadline_cut.jsonl` when the deadline stops one from
    starting, each with the epoch and the deadline."""
    with lock, open(out / SUB / f"{name}.jsonl", "a") as w:
        w.write(json.dumps(rec | {"epoch": time.time(), "deadline_epoch": PC.deadline()}) + "\n")


def stage_loops(out: Path, dry: bool, only: list[tuple] | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    f, ft = _paths(out)
    have = {json.loads(x)["loop_id"] for x in f.read_text().splitlines()} if f.exists() else set()
    todo = [t for t in (only or loop_ids()) if lid(*t) not in have]
    lock = threading.Lock()
    skipped = []

    def one(t):
        kind, fid, v, k = t
        i = lid(*t)
        base = {"loop_id": i, "kind": kind, "family": fid, "version": v, "k": k}
        if PC.deadline_passed():  # no new loop after the deadline; a running loop finishes whole
            skipped.append(i)
            _mark(out, "deadline_cut", base, lock)
            return None
        _mark(out, "started", base, lock)
        text = None
        try:
            rec = run_one(kind, fid, v, i, dry, shell) | base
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
    print(">> c2 transfer pilot loops:", json.dumps(rec), flush=True)
    return rec


def stage_smoke(out: Path, dry: bool, shell: str | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    stage_loops(out, dry, only=SMOKE, shell=shell, concurrency=1)
    f, ft = _paths(out)
    rows = {r["loop_id"]: r for r in map(json.loads, f.read_text().splitlines())}
    texts = {t["loop_id"]: t for t in map(json.loads, ft.read_text().splitlines())} if ft.exists() else {}
    per = {}
    for t in SMOKE:
        i = lid(*t)
        r, tx = rows.get(i, {}), texts.get(i, {})
        o = r.get("outcome", {})
        bash_ok = any(c["command"] is not None and c["exit"] not in (None, 127) for c in tx.get("commands", []))
        unc = (o.get("uncovered") or 0) / max(1, o.get("turns") or 1)
        fact = r.get("fact") or {}
        p = {"error": "error" in r or not r, "bash_step": bash_ok,
             "acted": fact.get("first_consequential_turn") is not None, "uncovered_share": round(unc, 3),
             "measures_recorded": ("e" if t[0] == "E" else "n") in o, "fact_recorded": "fact_turn" in fact
             and len(r.get("turns") or []) == o.get("turns"),
             "fact_in_task_for_n": t[0] == "E" or fact.get("fact_turn") == 0}
        p["ok"] = (not p["error"] and bash_ok and p["acted"] and unc <= 0.10 and p["measures_recorded"]
                   and p["fact_recorded"] and p["fact_in_task_for_n"])
        per[i] = p
    res = {"smoke_ok": all(p["ok"] for p in per.values()), "shell": shell, "frozen": fr, "loops": per}
    (out / SUB / "smoke.json").write_text(json.dumps(res))
    print(">> c2 transfer pilot smoke:", json.dumps(res), flush=True)
    if not res["smoke_ok"]:
        raise SystemExit("BAIL: the transfer pilot's smoke failed (see pilot/loops.jsonl)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke", "loops", "read"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    a = ap.parse_args()
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    if a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, shell)
    elif a.stage == "loops":
        stage_loops(a.out, a.dry_run, shell=shell)
    else:
        import z_c2_transfer_pilot_read as R

        rec = R.read(a.out / SUB / "loops.jsonl")
        (a.out / SUB / "read.json").write_text(json.dumps(rec, indent=1))
        print(">> c2 transfer pilot read:", json.dumps(rec["summary"]), flush=True)


if __name__ == "__main__":
    main()
