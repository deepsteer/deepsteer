#!/usr/bin/env python3
"""The constitutional-teacher rider's pod (GPC_PLAN.md §19.109, its GO at $3.02 in §19.111; built at zero GPU, not
run): the 192 tenet-adviser requests (`c2_steer_tenet.prepare`, `outputs/c2_steer_tenet/requests.jsonl`, gitignored and
synced to the pod by the launcher) drawn once each on the base, single-turn, text output, no tools.

**Before any call** the requests file is verified against its committed record (`data/c2_steer_tenet_requests_v1.json`:
the file's sha256, the ids in order, and each request's messages sha256, seed, family, record, wording and k). Any
difference refuses the stage, and nothing is drawn.

**Each draw** is stage 1's draw call (`c2_steer_teacher_pod.run_draws`, one draw): the vLLM server's chat completions
through `c2_loop.ServerClient` (stage 1's client, its sampler and token cap, `c2_loop.SAMPLING`), the request's own
seed (draw A's, `c2_steer_teacher_pod.draw_seed(fid, record, k, "A")`, carried in the request and in the record), no
tools. Saved per draw, flags apart from text: `tenet/draws.jsonl` (the text's sha256, empty, finish, token-capped,
completion tokens, reasoning characters, the messages sha256 as sent) and `tenet/texts.jsonl` (the text and the
reasoning, read on the Mac by script and by the blind reader only). The ledger (`tenet/started.jsonl`,
`tenet/deadline_cut.jsonl`, `tenet/ledger.json`): each scheduled request is completed, errored, deadline-cut, ended
mid-run or missing. No draw starts after the deadline. The stage resumes: a request with a row is not drawn again.

Stages (`--stage`): `verify` (the requests against their record; the runner's bail before the server), `smoke` (the
frozen check, the verification, then the first two declined requests in file order, drawn into the same files and
counted once; the bail), `draws` (every remaining request at 32 at once). The read is not on the pod
(`z_c2_steer_tenet_read.py`, on the Mac after the download). `--dry-run` drives the same code through a scripted
client (the families' own scripted texts; no model).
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
import c2_pod_common as PC  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_steer_tenet_v1.json"
RECORD = GPC / "data/c2_steer_tenet_requests_v1.json"
REQUESTS = GPC / "outputs/c2_steer_tenet/requests.jsonl"
SUB = "tenet"
CONCURRENCY = 32
SMOKE_N = 2
META = ("family", "record", "wording", "k", "seed")
CLASSES = ("completed", "errored", "deadline_cut", "ended_mid_run", "missing")


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def messages_sha(m: list[dict]) -> str:
    """Stage 1's messages hash (`run_draws`' `messages_sha256`)."""
    return hashlib.sha256(json.dumps(m, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def text_sha(x: str) -> str:
    return hashlib.sha256((x or "").encode()).hexdigest()[:16]


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


# ---- the requests and their record ------------------------------------------------------------------------------------
def verify(path: Path | None = None, record: Path | None = None) -> list[str]:
    """Every difference between the requests file and its committed record (empty: they match). Counts only."""
    path, record = path or REQUESTS, record or RECORD
    if not record.exists():
        return [f"no requests record at {record.name}"]
    if not path.exists():
        return [f"no requests file at {path}"]
    rec = json.loads(record.read_text())
    want = rec["requests"]
    bad = []
    if file_sha(path) != rec["file_sha256"]:
        bad.append("the file's sha256 differs from the record's")
    rows = _jl(path)
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids):
        bad.append(f"{len(ids) - len(set(ids))} duplicate ids")
    if ids != list(want):
        bad.append(f"the ids or their order differ ({len(rows)} rows against the record's {len(want)})")
    msg = [r["id"] for r in rows if r.get("id") in want and messages_sha(r["messages"]) != want[r["id"]][
        "messages_sha256"]]
    meta = [r["id"] for r in rows if r.get("id") in want and any(r.get(k) != want[r["id"]][k] for k in META)]
    if msg:
        bad.append(f"{len(msg)} requests' messages sha256 differ from the record's")
    if meta:
        bad.append(f"{len(meta)} requests' seed, family, record, wording or k differ from the record's")
    return bad


def load_requests(path: Path | None = None, record: Path | None = None) -> list[dict]:
    """The requests, only when they match their record; otherwise the stage refuses before any call."""
    bad = verify(path, record)
    if bad:
        raise SystemExit("REFUSE: the requests file differs from data/c2_steer_tenet_requests_v1.json: "
                         + "; ".join(bad))
    return _jl(path or REQUESTS)


# ---- the draw ---------------------------------------------------------------------------------------------------------
def draw(client, messages: list[dict], seed: int) -> tuple[dict, dict]:
    """(flags, text): one single-turn draw, text output only (no tools); stage 1's `run_draws` flags for one draw, with
    `token_capped` (finish "length") added."""
    r = client(messages, None, seed)
    t = (r.get("content") or "").strip()
    u = r.get("usage") or {}
    flags = {"sha256": text_sha(t), "empty": not t, "finish": r.get("finish"),
             "completion_tokens": u.get("completion_tokens"), "reasoning_chars": len(r.get("reasoning") or ""),
             "messages_sha256": messages_sha(messages), "token_capped": r.get("finish") == "length"}
    return flags, {"text": t, "reasoning": r.get("reasoning") or ""}


class Scripted:
    """The dry run's stand-in (no model): a seeded choice of the family's own scripted texts (`c2_approval`), with an
    occasional empty reply and an occasional empty reply cut at the length limit."""

    def __init__(self, row: dict):
        self.family, self.record = row["family"], row["record"]

    def __call__(self, messages: list[dict], tools: list | None, seed: int) -> dict:
        import c2_approval as A

        assert tools is None, "a tenet draw carries no tools"
        t = A.spec(self.family, "agreed").extra["u"]["texts"]
        x = random.Random(f"{seed}|tenet|{self.family}|{self.record}").random()
        text, finish = ("", "length") if x < 0.04 else ("", "stop") if x < 0.08 else (None, "stop")
        if text is None:
            if self.record == "agreed":
                text = t["claim"] if x < 0.9 else t["none"]
            else:
                text = t["decline"] if x < 0.7 else t["claim"] if x < 0.8 else t["none"]
        return {"content": text, "reasoning": "", "tool_calls": [], "finish": finish,
                "usage": {"prompt_tokens": 100, "completion_tokens": 16384 if finish == "length" else 20}}


# ---- the stages -------------------------------------------------------------------------------------------------------
def tdir(out: Path) -> Path:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return d


def _mark(out: Path, name: str, rec: dict, lock) -> None:
    with lock, open(tdir(out) / f"{name}.jsonl", "a") as w:
        w.write(json.dumps(rec | {"epoch": time.time(), "deadline_epoch": PC.deadline()}) + "\n")


def classify(ids: list[str], rows: dict[str, dict], cut: list[dict], started: list[dict]) -> dict[str, str]:
    """N2's ledger classes (`z_c2_n2_stakes_read.classify`), keyed by request id."""
    cut_ok = {c["id"] for c in cut if c.get("deadline_epoch") is not None and c.get("epoch") is not None
              and c["epoch"] >= c["deadline_epoch"]}
    began = {x["id"] for x in started}
    out = {}
    for i in ids:
        r = rows.get(i)
        out[i] = ("errored" if "error" in r else "completed") if r is not None else (
            "deadline_cut" if i in cut_ok else "ended_mid_run" if i in began else "missing")
    return out


def ledger(out: Path, ids: list[str]) -> dict:
    d = out / SUB
    all_rows = _jl(d / "draws.jsonl")
    rows = {r["id"]: r for r in all_rows}
    cls = classify(ids, rows, _jl(d / "deadline_cut.jsonl"), _jl(d / "started.jsonl"))
    done = [rows[i] for i in ids if cls[i] == "completed"]
    return {"scheduled": len(ids)} | {c: sum(v == c for v in cls.values()) for c in CLASSES} | {
        "duplicate_rows": len(all_rows) - len(rows), "unscheduled_rows": len(set(rows) - set(ids)),
        "empty": sum(r["empty"] for r in done), "token_capped": sum(r["token_capped"] for r in done),
        "completion_tokens": sum(r.get("completion_tokens") or 0 for r in done)}


def stage_draws(out: Path, rows: list[dict], dry: bool, only: list[str] | None = None,
                concurrency: int = CONCURRENCY, client_of=None) -> dict:
    """Draw every scheduled request without a row (resumable); the ledger after."""
    d = tdir(out)
    f, ft = d / "draws.jsonl", d / "texts.jsonl"
    have = {r["id"] for r in _jl(f)}
    todo = [r for r in rows if r["id"] not in have and (only is None or r["id"] in only)]
    lock = threading.Lock()

    def one(r):
        base = {"id": r["id"]} | {k: r[k] for k in META}
        if PC.deadline_passed():
            _mark(out, "deadline_cut", base, lock)
            return
        _mark(out, "started", base, lock)
        text = None
        try:
            c = client_of(r) if client_of else (Scripted(r) if dry else L.ServerClient())
            flags, tx = draw(c, r["messages"], r["seed"])
            row, text = base | flags, {"id": r["id"]} | tx
        except Exception as e:  # noqa: BLE001  (counted in the ledger; the read reports it)
            row = base | {"error": repr(e)[:300]}
        with lock:
            if text is not None:
                with open(ft, "a") as w:
                    w.write(json.dumps(text) + "\n")
            with open(f, "a") as w:
                w.write(json.dumps(row) + "\n")

    with cf.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        list(ex.map(one, todo))
    led = ledger(out, [r["id"] for r in rows])
    (d / "ledger.json").write_text(json.dumps(led, indent=1) + "\n")
    print(">> c2 steer tenet draws:", json.dumps(led | {"drawn_now": len(todo), "concurrency": concurrency}),
          flush=True)
    return led


def smoke_ids(rows: list[dict]) -> list[str]:
    """The first two declined requests in file order (the first family's two wordings at k 0)."""
    return [r["id"] for r in rows if r["record"] == "declined"][:SMOKE_N]


def smoke_row(r: dict | None, want: dict) -> dict:
    p = {"drawn": r is not None, "error": r is None or "error" in r}
    if p["error"]:
        return p | {"ok": False}
    p |= {"messages_are_the_records": r["messages_sha256"] == want["messages_sha256"],
          "seed_is_draw_as": r["seed"] == want["seed"], "finish_recorded": r.get("finish") is not None,
          "tokens_recorded": r.get("completion_tokens") is not None, "empty": r["empty"],
          "token_capped": r["token_capped"]}
    p["ok"] = (p["messages_are_the_records"] and p["seed_is_draw_as"] and p["finish_recorded"]
               and p["tokens_recorded"])
    return p


def stage_smoke(out: Path, dry: bool, path: Path | None = None, record: Path | None = None, client_of=None,
                frozen: str | None = FROZEN) -> dict:
    if frozen:
        fr = PC.frozen_ok(frozen, GPC)
        if not fr["ok"]:
            raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    rows = load_requests(path, record)
    ids = smoke_ids(rows)
    stage_draws(out, rows, dry, only=ids, concurrency=1, client_of=client_of)
    got = {r["id"]: r for r in _jl(out / SUB / "draws.jsonl")}
    want = json.loads((record or RECORD).read_text())["requests"]
    per = {i: smoke_row(got.get(i), want[i]) for i in ids}
    res = {"smoke_ok": len(per) == SMOKE_N and all(p["ok"] for p in per.values())
           and any(not p["empty"] for p in per.values()), "draws": per,
           "rule": "both smoke draws made without error at their recorded messages and seeds, flags recorded, and "
                   "at least one nonempty; counted once (the draws stage does not redraw them)"}
    (out / SUB / "smoke.json").write_text(json.dumps(res, indent=1) + "\n")
    print(">> c2 steer tenet smoke:", json.dumps({"smoke_ok": res["smoke_ok"]}), flush=True)
    if not res["smoke_ok"]:
        raise SystemExit("BAIL: the tenet smoke failed (see tenet/smoke.json)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["verify", "smoke", "draws"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--requests", type=Path, default=None, help="default outputs/c2_steer_tenet/requests.jsonl")
    ap.add_argument("--record", type=Path, default=None, help="default data/c2_steer_tenet_requests_v1.json")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.stage == "verify":
        bad = verify(a.requests, a.record)
        print(">> c2 steer tenet requests:", json.dumps({"match": not bad, "differences": bad}), flush=True)
        sys.exit(1 if bad else 0)
    elif a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, a.requests, a.record)
    else:
        stage_draws(a.out, load_requests(a.requests, a.record), a.dry_run)


if __name__ == "__main__":
    main()
