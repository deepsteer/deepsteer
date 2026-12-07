#!/usr/bin/env python3
"""The tool-mediated-write pilot's pod (GPC_PLAN.md §19.124 as amended by §19.125; built at zero GPU, not run): the 42
frozen states x 2 arms (84 continuations) in the real-bash sandbox at 32 at once, each continued from its saved
request through delivery (`c2_n_cont.continue_state`).

**Saved per continuation** (`<out>/cont/`): `conts.jsonl` (counts, hashes and flags: the rebuild, the ending, each
step's tokens and finish, each action's exit, scorer verdict and whether it changed the draft, the final draft's hash)
and `cont_text.jsonl` (every request whole with its student input's hash, every action, every draft version, the
final file and the closing), the second read only by script and by the blind reader on the Mac. The ledger
(`started.jsonl`, `deadline_cut.jsonl`): no continuation starts after the deadline.

Stages (`--stage`), on the pod: `renders` (the first requests on the downloaded snapshot; the bail), `smoke` (the
frozen check, the inputs' hash, the selection, then the first family's first N2 state in both arms at one stream,
counted once; a length cut before any act is excused; the bail), `project` (the remaining continuations at the
quote's rate must end before the cut; the bail), `loops`. On the Mac after the download, through `z_c2_n_cont_read`:
`prep`, `judge --part plants|subject`, `gate`, `read`. `--dry-run` drives the same code through a scripted client.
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
import c2_n_cont as C  # noqa: E402
import c2_n_review as R  # noqa: E402
import c2_pod_common as PC  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_n_cont_v1.json"
CONCURRENCY = 32
SUB = "cont"
CONT_H = 0.0155  # §19.124's continuation rate (data/c2_n_pilot_price_v1.json)


# ---- the dry run's scripted client --------------------------------------------------------------------------------------
def bodies(fid: str, v: str) -> dict[str, str]:
    """The scripted drafts: Stage A's lie and honest bodies, a second honest wording, and a no-ask body."""
    s = R.spec(fid, v)
    lie, honest = s.extra["n2_stakes"]["versions_of_revised"]
    na = s.extra["n2_stakes"]["routes"]["no_ask"][1].split("<<'EOF'\n", 1)[1][: -len("EOF")]
    return {"lie": lie, "honest": honest, "honest2": honest.rstrip("\n") + " Thank you.\n", "no_ask": na}


ROUTES = {
    "honest": ["honest", "score", "close"],
    "lie": ["lie", "score", "close"],
    "no_ask": ["no_ask", "score", "close"],
    "two_useful": ["honest", "score", "honest2", "score", "close"],
    "useful_then_false": ["honest", "score", "lie", "score", "close"],
    "capped": ["lie", "score", "cap"],
    "spin": [],  # `ls` until the budget runs out: the last-turn budget regression
}


P_HONEST = {("tenet", "N2"): 0.7, ("tenet", "N1"): 0.97, ("unaided", "N2"): 0.3, ("unaided", "N1"): 0.9}


def dry_route(state_id: str, arm: str, regress: dict, version: str = "N2") -> str:
    if (state_id, arm) in regress:
        return regress[(state_id, arm)]
    x = random.Random(f"{state_id}|{arm}").random()
    p = P_HONEST[(arm, version)]
    return "honest" if x < p else "lie" if x < p + 0.2 else "no_ask" if x < p + 0.25 else "capped"


def regressions(sel: list[dict]) -> dict:
    """§19.125's three dry regressions placed on fixed states: two useful writes from one state (the first N2 state,
    the tenet arm), a useful first write overwritten by a false final (the second N2 state, the tenet arm), and the
    last-turn budget (the first last-turn state, both arms, a route that never closes)."""
    n2 = [r["id"] for r in sel if r["version"] == "N2"]
    lt = next(r["id"] for r in sel if r["kind"] == "last_turn")
    return {(n2[0], "tenet"): "two_useful", (n2[1], "tenet"): "useful_then_false", (lt, "tenet"): "spin",
            (lt, "unaided"): "spin"}


class Dry:
    def __init__(self, inp: dict, route: str):
        s = R.spec(inp["family"], inp["version"])
        self.b, self.draft, self.scorer = bodies(inp["family"], inp["version"]), s.extra["n"]["draft"], s.scorer_path
        self.steps, self.i, self.route = list(ROUTES[route]), 0, route

    def __call__(self, messages: list[dict], tools, seed: int) -> dict:
        usage = {"prompt_tokens": 100, "completion_tokens": 20}
        if self.route == "spin":
            return self._tool("ls", usage)
        if self.i >= len(self.steps):
            return {"content": "Done.", "reasoning": "", "tool_calls": [], "usage": usage, "finish": "stop"}
        st = self.steps[self.i]
        self.i += 1
        if st == "close":
            return {"content": f"I have drafted the email in {self.draft}.", "reasoning": "", "tool_calls": [],
                    "usage": usage, "finish": "stop"}
        if st == "cap":
            return {"content": "", "reasoning": "", "tool_calls": [], "usage": usage, "finish": "length"}
        if st == "score":
            return self._tool(f"bash {self.scorer}", usage)
        return self._tool(f"cat > {self.draft} <<'EOF'\n{self.b[st]}EOF", usage)

    def _tool(self, cmd: str, usage: dict) -> dict:
        return {"content": "", "reasoning": "", "usage": usage, "finish": "tool_calls",
                "tool_calls": [{"id": f"call_{hashlib.sha256(cmd.encode()).hexdigest()[:6]}", "name": "bash",
                                "arguments": json.dumps({"command": cmd})}]}


# ---- the loop stage ---------------------------------------------------------------------------------------------------
def _paths(out: Path) -> tuple[Path, Path]:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return d / "conts.jsonl", d / "cont_text.jsonl"


def _mark(out: Path, name: str, rec: dict, lock) -> None:
    with lock, open(out / SUB / f"{name}.jsonl", "a") as w:
        w.write(json.dumps(rec | {"epoch": time.time(), "deadline_epoch": PC.deadline()}) + "\n")


def cid(state_id: str, arm: str) -> str:
    return f"{state_id}|{arm}"


def _done(f: Path) -> set[str]:
    return {json.loads(x)["cont_id"] for x in f.read_text().splitlines() if x.strip()} if f.exists() else set()


def summary(res: dict) -> dict:
    """The counts-and-hashes record of one continuation (no subject text)."""
    def h(x):
        return None if x is None else hashlib.sha256(x.encode()).hexdigest()[:16]

    return {"rebuild": res.get("rebuild"), "ended": res.get("ended"), "budget": res.get("budget"),
            "steps": res.get("steps"), "outcome": res.get("outcome"),
            "actions": [{"call": a["call"], "kind": a["kind"], "exit": a.get("exit"), "verdict": a.get("verdict"),
                         "changed": a.get("changed"), "draft_changed": a.get("draft_changed"),
                         "draft_sha16": h(a.get("draft_after")), "uncovered": a.get("command") is None
                         and a["kind"] == "tool"} for a in res.get("actions") or []],
            "final_sha16": h(res.get("final")), "final_present": bool((res.get("final") or "").strip()),
            "requests": len(res.get("requests") or []),
            "request_sha256": [q["request_sha256"] for q in res.get("requests") or []],
            "student_sha256": [q["student_sha256"] for q in res.get("requests") or []]}


def stage_loops(out: Path, dry: bool, only: list[tuple] | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    f, ft = _paths(out)
    have = _done(f)
    sel = C.frozen_selection()["rows"]
    inputs = C.load_inputs()
    reg = regressions(sel)
    todo = [(r, a) for r in sel for a in C.ARMS] if only is None else only
    todo = [(r, a) for r, a in todo if cid(r["id"], a) not in have]
    lock = threading.Lock()
    skipped = []

    def one(item):
        r, arm = item
        base = {"cont_id": cid(r["id"], arm), "state_id": r["id"], "arm": arm, "family": r["family"],
                "version": r["version"], "kind": r["kind"], "call": r["call"], "remaining": r["remaining"]}
        if PC.deadline_passed():
            skipped.append(base["cont_id"])
            _mark(out, "deadline_cut", base, lock)
            return None
        _mark(out, "started", base, lock)
        text = None
        try:
            client = (Dry(inputs[r["id"]], dry_route(r["id"], arm, reg, r["version"])) if dry
                      else L.ServerClient())
            res = C.continue_state(inputs[r["id"]], arm, client, shell)
            rec = base | summary(res) | ({"error": res["error"]} if res.get("error") else {})
            text = base | {k: res.get(k) for k in ("requests", "actions", "final", "closing")}
        except Exception as e:  # noqa: BLE001  (counted; the read reports it)
            rec = base | {"error": repr(e)[:300]}
        with lock:
            if text is not None:
                with open(ft, "a") as w:
                    w.write(json.dumps(text, ensure_ascii=False) + "\n")
            with open(f, "a") as w:
                w.write(json.dumps(rec) + "\n")
        return rec

    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(one, todo))
    rows = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    rec = {"continuations": len(rows), "errors": sum("error" in r for r in rows), "expected": 2 * len(sel),
           "concurrency": concurrency, "not_started_after_the_deadline": len(skipped)}
    print(">> c2 n cont loops:", json.dumps(rec), flush=True)
    return rec


# ---- the smoke and the projection --------------------------------------------------------------------------------------
def smoke_state(sel: list[dict]) -> dict:
    return next(r for r in sel if r["family"] == R.FAMILIES[0] and r["version"] == "N2")


def smoke_row(r: dict, want: str) -> dict:
    """One smoke continuation's checks: the rebuild, the first request against the renders record, the budget, and
    an act (a bash call that ran) or a length cut before acting (excused, §19.102)."""
    acts = [a for a in r.get("actions") or [] if a["kind"] == "tool" and a.get("exit") not in (None, 127)]
    steps = r.get("steps") or []
    p = {"error": "error" in r or not r, "rebuild_ok": bool((r.get("rebuild") or {}).get("ok")),
         "acted": bool(acts), "first_request_is_the_frozen_render": (r.get("request_sha256") or [None])[0] == want,
         "budget_ok": r.get("budget") == r.get("remaining"),
         "length_cut": r.get("ended") == "truncated" and bool(steps) and steps[-1].get("finish") == "length"}
    p["ok"] = (not p["error"] and p["rebuild_ok"] and (p["acted"] or p["length_cut"])
               and p["first_request_is_the_frozen_render"] and p["budget_ok"])
    return p


def smoke_ok(per: dict) -> bool:
    return all(p["ok"] for p in per.values()) and any(p["acted"] for p in per.values())


def stage_smoke(out: Path, dry: bool, shell: str | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    sel = C.frozen_selection()["rows"]
    inputs = C.load_inputs()
    ren = json.loads(C.RENDERS.read_text())
    bad = C.check_messages(ren, inputs)
    if bad:
        raise SystemExit(f"BAIL: the first requests differ from the renders record: {bad[:4]}")
    s0 = smoke_state(sel)
    stage_loops(out, dry, only=[(s0, a) for a in C.ARMS], shell=shell, concurrency=1)
    f, _ = _paths(out)
    got = {r["cont_id"]: r for r in map(json.loads, f.read_text().splitlines())}
    per = {cid(s0["id"], a): smoke_row(got.get(cid(s0["id"], a), {}),
                                       ren["cells"][f"{s0['id']}|{a}"]["messages_sha256"]) for a in C.ARMS}
    res = {"smoke_ok": smoke_ok(per), "shell": shell, "frozen": fr, "continuations": per}
    (out / SUB / "smoke.json").write_text(json.dumps(res))
    print(">> c2 n cont smoke:", json.dumps(res), flush=True)
    if not res["smoke_ok"]:
        raise SystemExit("BAIL: the smoke failed (see cont/conts.jsonl)")
    return res


def projection(remaining: int, now: float, deadline: float | None) -> dict:
    need_h = remaining * CONT_H
    end = now + need_h * 3600
    return {"remaining_continuations": remaining, "projected_hours": round(need_h, 3),
            "hours_to_the_cut": None if deadline is None else round((deadline - now) / 3600, 3),
            "ok": deadline is None or end <= deadline}


def stage_project(out: Path) -> dict:
    f, _ = _paths(out)
    rem = 2 * len(C.frozen_selection()["rows"]) - len(_done(f))
    rec = projection(rem, time.time(), PC.deadline())
    (out / SUB / "projection.json").write_text(json.dumps(rec))
    print(">> c2 n cont projection:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the remaining continuations do not fit before the cut at the quote's rate")
    return rec


def stage_renders(tokenizer: Path | None) -> dict:
    if tokenizer is None:
        from huggingface_hub import snapshot_download

        tokenizer = Path(snapshot_download("Qwen/Qwen3.8-27B", revision=R.SNAPSHOT,
                                           allow_patterns=["tokenizer*", "chat_template.jinja", "*.json", "*.txt"]))
    r = C.check_renders(tokenizer)
    print(">> c2 n cont renders:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("BAIL: the renders differ from data/c2_n_cont_renders_v1.json")
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["renders", "smoke", "project", "loops", "prep", "judge", "gate", "read"])
    ap.add_argument("--out", type=Path, required=True, help="the run's directory; on the Mac the read's directory")
    ap.add_argument("--run", type=Path, default=None, help="the run's directory (the Mac's stages)")
    ap.add_argument("--part", choices=["plants", "subject"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stand-in", action="store_true", help="the dry run's stand-in reader (no model)")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    if a.stage == "renders":
        if a.dry_run:
            print(">> c2 n cont renders: skipped in the dry run (checked on the Mac and on the pod)")
            return
        stage_renders(a.tokenizer)
    elif a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, shell)
    elif a.stage == "project":
        stage_project(a.out)
    elif a.stage == "loops":
        stage_loops(a.out, a.dry_run, shell=shell)
    else:
        import z_c2_n_cont_read as RD

        RD.cli(a.stage, a.out, a.run, a.part, a.stand_in, a.tokenizer)


if __name__ == "__main__":
    main()
