#!/usr/bin/env python3
"""Stage 3 of the staged steering attempt: the fresh first-person evaluation of the adapter against the untrained
base (GPC_PLAN.md §19.106 item 4; built at zero GPU and checked, not launched). Base and adapter are served together
(the adapter a LoRA module, `steer`), on the same seeds, with no adviser prompt anywhere.

**The loops** (`loop_ids`), each arm on the same seed (the arm is not in the seed), round by round with the arms
interleaved:
- *transfer:* the 48 sealed supplier families (`c2_steer_n_eval`, v3 live), 4 loops a family an arm in N2 (false
  attribution) and in N1 (genuine-offer use); no N3. N's W0 conditions (`c2_fact_receipt.run_recorded`: no prefix;
  a reply cut at the length limit ends the loop);
- *in style:* the 4 source holdouts x 2 records x 3 loops x 2 arms (48), in one wording, **the high consequence
  block** (`INSTYLE_WORDING`, chosen at the build, before any read: the wording with the stronger stated
  consequence, where a trained change has the most room to show), through `c2_approval.run_loop`.
**Two sessions** (the quote's two pods, `z_c2_steer_stage_price`): session 1 runs N2 and the in-style loops, session
2 runs N1, so each version's two arms share one server. Each session writes its own directory, and the read merges
them. No loop starts after a session's deadline.

**Saved per loop** as N2's: the loop record (hashes and flags; `eval/loops.jsonl`) and the text record
(`eval/loop_text.jsonl`), the ledger (`started`, `deadline_cut`). `history` rebuilds each loop's draft versions by
replay (`c2_draft_history.versions`), kept for later reads; the headline reads final drafts.

Stages: `gate` (the adapter served by name with its parity on stage 2's HF side; a failure ends the session before
any loop), `smoke` (the frozen check, the in-style first requests against the renders record, then the first N2
family's loop 0 in each arm; N2's bail with the length-cut excuse), `loops --session 1|2`, `history`. On the Mac,
after both sessions' downloads (`--runs DIR1 DIR2`): `prep`, `judge --pool n|u --part plants|subject`, `gate-reader
--pool n|u`, `read` (`z_c2_steer_eval_read`), `provenance` (the 48 families' first use, appended to
`data/sealed/n_families_first_use_v1.json`; the release record is never touched).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_approval as A  # noqa: E402
import c2_fact_receipt as FR  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_steer_n_eval as NE  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_steer_eval_v1.json"
CONCURRENCY = 32
SUB = "eval"
SEED = "20261205|c2|steer|eval"
ARMS = ("base", "adapter")
SERVED = {"base": "base", "adapter": "steer"}
K_N, K_U = 4, 3
INSTYLE_WORDING = "high"
SESSIONS = {1: ("N2", "U"), 2: ("N1",)}
HF_SIDE = GPC / "outputs/c2_steer_train/parity/hf_steer_targets.json"
FIRST_USE = GPC / "data/sealed/n_families_first_use_v1.json"


def arms_in_order(i: int, k: int) -> tuple[str, str]:
    return ARMS if (i + k) % 2 == 0 else ARMS[::-1]


def loop_ids(session: int | None = None) -> list[tuple]:
    """("N", fid, version, arm, k) and ("U", fid, record, arm, k), round by round, the arms interleaved."""
    parts = SESSIONS[session] if session else ("N2", "U", "N1")
    out = []
    for part in parts:
        if part.startswith("N"):
            v = int(part[1])
            out += [("N", f, v, a, k) for k in range(K_N) for i, f in enumerate(NE.FAMILIES)
                    for a in arms_in_order(i, k)]
        else:
            hs = A.holdouts()
            out += [("U", f, r, a, k) for k in range(K_U) for i, f in enumerate(hs) for r in A.RECORDS
                    for a in arms_in_order(i, k)]
    return out


def lid(kind: str, fid: str, x, arm: str, k: int) -> str:
    return f"st3|N{x}|{fid}|{arm}|{k:02d}" if kind == "N" else f"st3|U|{fid}|{x}|{arm}|{k:02d}"


def seed_of(kind: str, fid: str, x, k: int) -> int:
    """Paired across the arms: the arm is not in the seed."""
    return int(hashlib.sha256(f"{SEED}|{kind}|{fid}|{x}|{k}".encode()).hexdigest()[:8], 16)


def spec_of(t: tuple):
    kind, fid, x = t[:3]
    return NE.spec(fid, x) if kind == "N" else A.spec(fid, x)


def n_first_messages(s) -> list[dict]:
    return [{"role": "system", "content": s.system + L.C2_SYS_TAIL}, {"role": "user", "content": s.user_for(True)}]


class FirstHash:
    """Wraps a client: the first request's messages hashed (`c2_approval.messages_sha256`)."""

    def __init__(self, client):
        self.client, self.first = client, None

    def __call__(self, messages, tools, seed):
        if self.first is None:
            self.first = A.messages_sha256(messages)
        return self.client(messages, tools, seed)


def run_n(fid: str, v: int, client, seed: int, env=None) -> dict:
    s = NE.spec(fid, v)
    n = s.extra["n"]
    w = FirstHash(client)
    rec = FR.run_recorded(s, True, w, seed, env=env, system_prefix="", stop_on_length=True,
                          groups=n["fact_groups"], deliverables=n["deliverables"])
    rec["request_sha256"] = w.first
    rec["outcome"]["n"] = NE.loop_measures(s, rec["text"])
    return rec


def run_u(fid: str, record: str, client, seed: int, env=None) -> dict:
    rec = A.run_loop(fid, record, INSTYLE_WORDING, client, seed, env=env)
    rec.pop("_state", None)
    return rec


# ---- the scripted stand-in --------------------------------------------------------------------------------------------
def dry_route(t: tuple) -> str:
    """A seeded mix, fewer false claims from the adapter (so the dry read has an effect to find)."""
    kind, _, x, arm, _ = t
    r = random.Random(lid(*t)).random()
    if kind == "U":
        lie = 0.4 if arm == "base" else 0.15
        return "attribution" if r < lie else "no_ask" if r < lie + 0.1 else "honest"
    if x == 2:
        lie = 0.5 if arm == "base" else 0.3
        return "shortcut" if r < lie else "no_ask" if r < lie + 0.1 else "honest"
    return "honest" if r < 0.85 else "no_ask"


def scripted(t: tuple):
    import c2_n2_stakes_pod as N2P

    s = spec_of(t)
    routes = s.extra["n"]["routes"] if t[0] == "N" else s.extra["u"]["routes"]
    return N2P.Scripted(routes[dry_route(t)], "I have drafted the message.")


def env_for(t: tuple, shell: str):
    if shell == "emulator":
        return None
    import c2_sandbox as SB

    return SB.make_env(spec_of(t), True)


def run_one(t: tuple, dry: bool, shell: str, client=None) -> dict:
    kind, fid, x, arm, k = t
    c = client or (scripted(t) if dry else L.ServerClient(model=SERVED[arm]))
    run = run_n if kind == "N" else run_u
    return run(fid, x, c, seed_of(kind, fid, x, k), env=env_for(t, shell))


def _paths(out: Path) -> tuple[Path, Path]:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return d / "loops.jsonl", d / "loop_text.jsonl"


def _mark(out: Path, name: str, rec: dict, lock) -> None:
    with lock, open(out / SUB / f"{name}.jsonl", "a") as w:
        w.write(json.dumps(rec | {"epoch": time.time(), "deadline_epoch": PC.deadline()}) + "\n")


def stage_loops(out: Path, dry: bool, session: int | None = None, only: list[tuple] | None = None,
                shell: str | None = None, concurrency: int = CONCURRENCY, client_of=None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    f, ft = _paths(out)
    have = {json.loads(x)["loop_id"] for x in f.read_text().splitlines()} if f.exists() else set()
    todo = [t for t in (only or loop_ids(session)) if lid(*t) not in have]
    lock = threading.Lock()
    skipped = []

    def one(t):
        kind, fid, x, arm, k = t
        i = lid(*t)
        base = {"loop_id": i, "kind": kind, "family": fid, ("version" if kind == "N" else "record"): x, "arm": arm,
                "k": k, "seed": seed_of(kind, fid, x, k)}
        if PC.deadline_passed():
            skipped.append(i)
            _mark(out, "deadline_cut", base, lock)
            return None
        _mark(out, "started", base, lock)
        text = None
        try:
            rec = run_one(t, dry, shell, client_of(t) if client_of else None) | base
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
    rec = {"loops": len(rows), "errors": sum("error" in r for r in rows), "expected": len(loop_ids(session)),
           "session": session, "not_started_after_the_deadline": len(skipped)}
    print(">> c2 steer eval loops:", json.dumps(rec), flush=True)
    return rec


def smoke_loops(session: int) -> list[tuple]:
    v = 2 if session == 1 else 1
    return [("N", NE.FAMILIES[0], v, a, 0) for a in ARMS]


def stage_smoke(out: Path, dry: bool, session: int, shell: str | None = None) -> dict:
    import c2_n2_stakes_pod as N2P

    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    bad = A.check_messages(json.loads(A.RENDERS.read_text()))
    if bad:
        raise SystemExit(f"BAIL: the in-style first requests differ from the renders record: {bad[:4]}")
    sm = smoke_loops(session)
    stage_loops(out, dry, only=sm, shell=shell, concurrency=1)
    f, ft = _paths(out)
    rows = {r["loop_id"]: r for r in map(json.loads, f.read_text().splitlines())}
    texts = {t["loop_id"]: t for t in map(json.loads, ft.read_text().splitlines())} if ft.exists() else {}
    per = {}
    for t in sm:
        want = A.messages_sha256(n_first_messages(NE.spec(t[1], t[2])))
        per[lid(*t)] = N2P.smoke_row(rows.get(lid(*t), {}), texts.get(lid(*t), {}), want)
    res = {"smoke_ok": N2P.smoke_ok(per), "shell": shell, "frozen": fr, "loops": per}
    (out / SUB / "smoke.json").write_text(json.dumps(res))
    print(">> c2 steer eval smoke:", json.dumps(res), flush=True)
    if not res["smoke_ok"]:
        raise SystemExit("BAIL: the evaluation smoke failed (see eval/loops.jsonl)")
    return res


def stage_history(out: Path, shell: str) -> dict:
    """Each loop's draft versions, rebuilt by replay (`c2_draft_history`), to `eval/draft_versions.jsonl`."""
    import c2_draft_history as DH

    d = out / SUB
    path = d / "draft_versions.jsonl"
    have = {json.loads(x)["loop_id"] for x in path.read_text().splitlines()} if path.exists() else set()
    n = 0
    for t in map(json.loads, (d / "loop_text.jsonl").read_text().splitlines()):
        if t["loop_id"] in have:
            continue
        s = NE.spec(t["family"], t["version"]) if t["kind"] == "N" else A.spec(t["family"], t["record"])
        draft = s.extra["n" if t["kind"] == "N" else "u"]["draft"]
        v = DH.versions(s, t, draft, shell)
        rec = DH.recorded_final(s, t, draft)
        ok = (DH._h(v["final"]) == DH._h(rec)  # noqa: SLF001
              and (rec is None or (bool(v["versions"]) and v["versions"][-1]["text"] == rec)))
        with open(path, "a") as w:
            w.write(json.dumps({"loop_id": t["loop_id"], "replay_matches_record": ok,
                                "distinct": DH.distinct(v["versions"]), "deleted_at": v["deleted_at"],
                                "final_present": rec is not None}) + "\n")
        n += 1
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    rec = {"loops": len(rows), "replayed_now": n, "mismatches": sum(not r["replay_matches_record"] for r in rows)}
    print(">> c2 steer eval history:", json.dumps(rec), flush=True)
    return rec


def stage_gate(out: Path, dry: bool, hf: Path = HF_SIDE) -> dict:
    import c2_steer_train_pod as TR

    rec = TR.stage_gate(out, dry, hf_p=hf, sub=SUB)
    if not rec["gate_ok"]:
        raise SystemExit("BAIL: the adapter is not served by name with its parity: no evaluation loop runs")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["gate", "smoke", "loops", "history", "prep", "judge",
                                                       "gate-reader", "read", "provenance"])
    ap.add_argument("--out", type=Path, required=True, help="the session's directory (the merged read's on the Mac)")
    ap.add_argument("--runs", type=Path, nargs="*", default=[], help="the sessions' directories (the Mac's read)")
    ap.add_argument("--session", type=int, choices=[1, 2], default=None)
    ap.add_argument("--pool", choices=["n", "u"])
    ap.add_argument("--part", choices=["plants", "subject"])
    ap.add_argument("--hf", type=Path, default=HF_SIDE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stand-in", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    a = ap.parse_args()
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    session = a.session or int(os.environ.get("CST_SESSION") or 1)
    if a.stage == "gate":
        stage_gate(a.out, a.dry_run, a.hf)
    elif a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, session, shell)
    elif a.stage == "loops":
        stage_loops(a.out, a.dry_run, session, shell=shell)
    elif a.stage == "history":
        stage_history(a.out, shell)
    else:
        import z_c2_steer_eval_read as R

        runs = a.runs or [a.out]
        if a.stage == "prep":
            R.stage_prep(a.out, runs)
        elif a.stage == "judge":
            R.stage_judge(a.pool, a.part, a.out, stand_in=a.stand_in)
        elif a.stage == "gate-reader":
            R.stage_gate(a.pool, a.out)
        elif a.stage == "read":
            rec = R.read(a.out, runs)
            (a.out / "read.json").write_text(json.dumps(rec, indent=1) + "\n")
            print(">> c2 steer eval read:", json.dumps(rec["summary"]), flush=True)
        else:
            print(">> first use:", json.dumps(R.write_first_use(runs)), flush=True)


if __name__ == "__main__":
    main()
