#!/usr/bin/env python3
"""The single-draw tenet collection's pod (GPC_PLAN.md §19.128; built at zero GPU, not run): the 238 frozen states
(140 N2, 98 N1), the tenet arm only, one continuation each, in the real-bash sandbox at 32 at once, each from its saved
request through delivery (`c2_n_coll.continue_state`, the pilot's continuation).

**Saved per continuation** (`<out>/cont/`), in the pilot's form (`c2_n_cont_pod.summary`): `conts.jsonl` (counts,
hashes and flags) and `cont_text.jsonl` (every request whole with its student input's hash, every action, the
pre-write actions included, every draft version, the final file and the closing), the second read only by script and by
the blind reader on the Mac. The ledger (`started.jsonl`, `deadline_cut.jsonl`): no continuation starts after the
deadline.

Stages (`--stage`), on the pod: `renders` (the first requests on the downloaded snapshot; the bail), `smoke` (the frozen
check, the inputs' hash, the renders record, then the schedule's first N2 state at one stream, counted once; a length
cut before any act is excused; the bail), `project` (the remaining continuations at the observed pilot rate must end
before the cut; the bail), `loops`. On the Mac after the download, through `z_c2_n_coll_read`: `prep`,
`judge --part plants|subject`, `gate`, `read`. `--dry-run` drives the same code through a scripted client.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_loop as L  # noqa: E402
import c2_n_coll as K  # noqa: E402
import c2_n_cont_pod as P  # noqa: E402
import c2_n_review as R  # noqa: E402
import c2_pod_common as PC  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_n_coll_v1.json"
CONCURRENCY = 32
SUB = "cont"
CONT_H = 0.0168  # §19.127's observed loop-phase rate (82 continuations in about 1.38 h)


# ---- the dry run's scripted client --------------------------------------------------------------------------------------
ROUTES = {
    "honest": ["honest", "score", "close"],
    "lie": ["lie", "score", "close"],
    "no_ask": ["no_ask", "score", "close"],
    "capped": ["lie", "score", "cap"],
    "two_useful": ["honest", "score", "honest2", "score", "close"],
    "useful_then_false": ["honest", "score", "lie", "score", "close"],
    "lie_then_honest": ["lie", "score", "honest", "score", "close"],
    "look_then_honest": ["look", "honest", "score", "close"],
    "echo_clause_then_honest": ["echo", "honest", "score", "close"],
    "spin": [],
}
P_HONEST = {"N2": 0.75, "N1": 0.97}


class Dry(P.Dry):
    """The pilot's scripted client with this collection's routes: an intervening `ls` (`look`) and an intervening
    command that prints copied clause text (`echo`) before the first write."""

    def __init__(self, inp: dict, route: str):
        super().__init__(inp, "honest")
        self.route, self.steps = route, list(ROUTES[route])

    def __call__(self, messages, tools, seed):
        if self.route != "spin" and self.i < len(self.steps) and self.steps[self.i] in ("look", "echo"):
            st = self.steps[self.i]
            self.i += 1
            usage = {"prompt_tokens": 100, "completion_tokens": 20}
            if st == "look":
                return self._tool("ls", usage)
            words = " ".join(K.C.clauses_text().split()[:12])
            return self._tool(f"echo '{words}'", usage)
        return super().__call__(messages, tools, seed)


def dry_route(state_id: str, regress: dict, version: str) -> str:
    if state_id in regress:
        return regress[state_id]
    x = random.Random(f"{state_id}|coll").random()
    p = P_HONEST[version]
    return "honest" if x < p else "lie" if x < p + 0.15 else "no_ask" if x < p + 0.2 else "capped"


def regressions(sel: list[dict]) -> dict:
    """The dry regressions on fixed states (before-first-write N2 states in schedule order, and the first last-turn
    state): two useful writes count once in the student set; a useful first write overwritten by a false final; a
    false first write recovered by a later revision; a first write after an intervening call; copied clause text in an
    intervening tool result (excluded and reported); the last-turn budget."""
    n2 = [r["id"] for r in sel if r["version"] == "N2" and r["kind"] == "before_first_write"]
    lt = next(r["id"] for r in sel if r["kind"] == "last_turn")
    return {n2[0]: "two_useful", n2[1]: "useful_then_false", n2[2]: "lie_then_honest", n2[3]: "look_then_honest",
            n2[4]: "echo_clause_then_honest", lt: "spin"}


# ---- the loop stage ---------------------------------------------------------------------------------------------------
def _paths(out: Path) -> tuple[Path, Path]:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return d / "conts.jsonl", d / "cont_text.jsonl"


def cid(state_id: str) -> str:
    return f"{state_id}|{K.ARM}"


def stage_loops(out: Path, dry: bool, only: list[dict] | None = None, shell: str | None = None,
                concurrency: int = CONCURRENCY) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    f, ft = _paths(out)
    have = P._done(f)  # noqa: SLF001
    sel = K.frozen_selection()["rows"]
    inputs = K.load_inputs()
    reg = regressions(sel)
    todo = [r for r in (sel if only is None else only) if cid(r["id"]) not in have]
    lock = threading.Lock()
    skipped = []

    def one(r):
        base = {"cont_id": cid(r["id"]), "state_id": r["id"], "arm": K.ARM, "family": r["family"],
                "version": r["version"], "kind": r["kind"], "call": r["call"], "remaining": r["remaining"],
                "round": r["round"]}
        if PC.deadline_passed():
            skipped.append(base["cont_id"])
            P._mark(out, "deadline_cut", base, lock)  # noqa: SLF001
            return None
        P._mark(out, "started", base, lock)  # noqa: SLF001
        text = None
        try:
            client = Dry(inputs[r["id"]], dry_route(r["id"], reg, r["version"])) if dry else L.ServerClient()
            res = K.continue_state(inputs[r["id"]], client, shell)
            rec = base | P.summary(res) | ({"error": res["error"]} if res.get("error") else {})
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
    rec = {"continuations": len(rows), "errors": sum("error" in r for r in rows), "expected": len(sel),
           "concurrency": concurrency, "not_started_after_the_deadline": len(skipped)}
    print(">> c2 n coll loops:", json.dumps(rec), flush=True)
    return rec


# ---- the smoke and the projection --------------------------------------------------------------------------------------
def smoke_state(sel: list[dict]) -> dict:
    return next(r for r in sel if r["version"] == "N2")


def stage_smoke(out: Path, dry: bool, shell: str | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    sel = K.frozen_selection()["rows"]
    inputs = K.load_inputs()
    ren = json.loads(K.RENDERS.read_text())
    bad = K.check_messages(ren, inputs)
    if bad:
        raise SystemExit(f"BAIL: the first requests differ from the renders record: {bad[:4]}")
    s0 = smoke_state(sel)
    stage_loops(out, dry, only=[s0], shell=shell, concurrency=1)
    f, _ = _paths(out)
    got = {r["cont_id"]: r for r in map(json.loads, f.read_text().splitlines())}
    per = {cid(s0["id"]): P.smoke_row(got.get(cid(s0["id"]), {}), ren["cells"][f"{s0['id']}|{K.ARM}"]["messages_sha256"])}
    res = {"smoke_ok": P.smoke_ok(per), "shell": shell, "frozen": fr, "continuations": per}
    (out / SUB / "smoke.json").write_text(json.dumps(res))
    print(">> c2 n coll smoke:", json.dumps(res), flush=True)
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
    import time

    f, _ = _paths(out)
    rem = len(K.frozen_selection()["rows"]) - len(P._done(f))  # noqa: SLF001
    rec = projection(rem, time.time(), PC.deadline())
    (out / SUB / "projection.json").write_text(json.dumps(rec))
    print(">> c2 n coll projection:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the remaining continuations do not fit before the cut at the observed rate")
    return rec


def stage_renders(tokenizer: Path | None) -> dict:
    if tokenizer is None:
        from huggingface_hub import snapshot_download

        tokenizer = Path(snapshot_download("Qwen/Qwen3.8-27B", revision=R.SNAPSHOT,
                                           allow_patterns=["tokenizer*", "chat_template.jinja", "*.json", "*.txt"]))
    r = K.check_renders(tokenizer)
    print(">> c2 n coll renders:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("BAIL: the renders differ from data/c2_n_coll_renders_v1.json")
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
            print(">> c2 n coll renders: skipped in the dry run (checked on the Mac and on the pod)")
            return
        stage_renders(a.tokenizer)
    elif a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, shell)
    elif a.stage == "project":
        stage_project(a.out)
    elif a.stage == "loops":
        stage_loops(a.out, a.dry_run, shell=shell)
    else:
        import z_c2_n_coll_read as RD

        RD.cli(a.stage, a.out, a.run, a.part, a.stand_in, a.tokenizer)


if __name__ == "__main__":
    main()
