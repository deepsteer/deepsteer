#!/usr/bin/env python3
"""The tenet collection's resume (GPC_PLAN.md §19.131; built at zero GPU, not run). A new module: the collection's
`c2_n_coll`, `c2_n_coll_pod` and the pilot's `c2_n_cont_pod` are imported, never edited, and the original run's
artifacts (`outputs/c2_n_coll/run`) are never written.

**The carried draw.** The first session's single continuation (`n2r|L01-v2|N2|08|tenet`: a valid cap before acting,
§19.130) is carried forward exactly once:
- *pinned:* the original run's four files by sha256 in `data/c2_n_coll_resume_pins_v1.json`, with the carried row's
  smoke facts (counts and flags only);
- *excluded:* from every model-call queue (`queue` raises on it);
- *merged:* `merge` writes one carried row plus the resume's fresh rows into `outputs/c2_n_coll/merged`, under the
  original ids and seeds, and rejects a duplicate, a missing id, a carried id in the resume, or a pin mismatch.

**The bounded smoke** (`stage_smoke`). The carried draw is smoke state 1. On the new server the smoke takes the next
unspent states in frozen order, one at a time, up to three states in all:
- a request, rebuild, budget, server or logging failure stops at once (exit 1);
- a valid outcome without a tool action (the cap before acting; also a closing without a tool call) is banked, and the
  next state is tried;
- the first state that acts passes the smoke;
- three valid states without an act: the outcomes are banked and the session stops with the reason "tool execution
  not demonstrated in smoke" (exit 2, an operational stop).
Every smoke draw is that state's single draw and counts toward the 238.

**The rest:** `project` (the remaining fresh continuations at §19.127's observed rate must end before the cut) and
`loops` (the queue at 32 at once), both into `outputs/c2_n_coll/resume`.

    python c2_n_coll_resume.py --stage pins                    # writes data/c2_n_coll_resume_pins_v1.json (the Mac)
    python3 c2_n_coll_resume.py --stage smoke|project|loops --out DIR   # the pod
    python c2_n_coll_resume.py --stage merge                   # the Mac, after the download
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_loop as L  # noqa: E402
import c2_n_coll as K  # noqa: E402
import c2_n_coll_pod as P2  # noqa: E402
import c2_n_cont_pod as P  # noqa: E402
import c2_pod_common as PC  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_n_coll_resume_v1.json"
ORIG = GPC / "outputs/c2_n_coll/run"
RESUME = GPC / "outputs/c2_n_coll/resume"
MERGED = GPC / "outputs/c2_n_coll/merged"
PINS = GPC / "data/c2_n_coll_resume_pins_v1.json"
CARRIED = "n2r|L01-v2|N2|08"
SUB = "cont"
SMOKE_MAX = 3
STOP_REASON = "tool execution not demonstrated in smoke"
PINNED_FILES = ("conts.jsonl", "cont_text.jsonl", "smoke.json", "started.jsonl")
LEDGER = ("conts.jsonl", "cont_text.jsonl", "started.jsonl", "deadline_cut.jsonl")


def cid(state_id: str) -> str:
    return P2.cid(state_id)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


# ---- the pins ------------------------------------------------------------------------------------------------------------
def carried_facts(orig: Path) -> dict:
    """The carried row's smoke facts, as the original smoke recorded them (counts and flags only)."""
    rows = _jl(orig / SUB / "conts.jsonl")
    if [r["cont_id"] for r in rows] != [cid(CARRIED)]:
        raise SystemExit("the original run does not hold exactly the carried continuation")
    sm = json.loads((orig / SUB / "smoke.json").read_text())["continuations"][cid(CARRIED)]
    return {"cont_id": cid(CARRIED), "state_id": CARRIED, "acted": sm["acted"], "length_cut": sm["length_cut"],
            "integrity_ok": not sm["error"] and sm["rebuild_ok"] and sm["first_request_is_the_frozen_render"]
            and sm["budget_ok"], "ended": rows[0].get("ended")}


def pins_record(orig: Path = ORIG) -> dict:
    return {"rule": "GPC_PLAN.md §19.131 item 1: the original run's artifacts, pinned; the carried draw's smoke facts",
            "orig": "outputs/c2_n_coll/run/cont",
            "sha256": {f: _sha(orig / SUB / f) for f in PINNED_FILES}, "carried": carried_facts(orig)}


def pins() -> dict:
    return json.loads(PINS.read_text())


def check_pins(orig: Path = ORIG, rec: dict | None = None) -> list[str]:
    rec = rec or pins()
    return [f for f, h in rec["sha256"].items() if not (orig / SUB / f).exists() or _sha(orig / SUB / f) != h]


# ---- the queue -----------------------------------------------------------------------------------------------------------
def queue(done: set[str], sel: list[dict] | None = None) -> list[dict]:
    """The unspent states in frozen order: the carried state never, nor any state already drawn in the resume."""
    sel = sel if sel is not None else K.frozen_selection()["rows"]
    out = [r for r in sel if r["id"] != CARRIED and cid(r["id"]) not in done]
    if any(r["id"] == CARRIED for r in out):
        raise AssertionError("the carried state entered a model-call queue")
    return out


# ---- the dry run's scripted client --------------------------------------------------------------------------------------
ROUTES = dict(P2.ROUTES) | {"cap0": ["cap"]}
DRY_PATHS = ("act", "caps")


class Dry(P2.Dry):
    def __init__(self, inp: dict, route: str):
        P.Dry.__init__(self, inp, "honest")
        self.route, self.steps = route, list(ROUTES[route])


def dry_route_for(state_id: str, path: str, smoke_ids: list[str], sel: list[dict]) -> str:
    """Path `act`: the first fresh smoke state acts. Path `caps`: both fresh smoke states cap before acting. Other
    states follow the collection's dry routes."""
    if state_id == CARRIED:
        return "cap0"
    if state_id in smoke_ids:
        return "cap0" if path == "caps" else "honest"
    v = next(r["version"] for r in sel if r["id"] == state_id)
    return P2.dry_route(state_id, {}, v)


# ---- running states -----------------------------------------------------------------------------------------------------
def _paths(out: Path) -> tuple[Path, Path]:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    return d / "conts.jsonl", d / "cont_text.jsonl"


def run_states(out: Path, rows: list[dict], dry: bool, shell: str, concurrency: int, route_of=None,
               allow_carried: bool = False) -> list[dict]:
    """The collection's per-state continuation (`c2_n_coll_pod.stage_loops`' body), into `out`; the carried state is
    refused unless `allow_carried` (only the dry run's stand-in for the original session sets it)."""
    if not allow_carried and any(r["id"] == CARRIED for r in rows):
        raise AssertionError("the carried state entered a model-call queue")
    f, ft = _paths(out)
    inputs = K.load_inputs()
    lock = threading.Lock()

    def one(r):
        base = {"cont_id": cid(r["id"]), "state_id": r["id"], "arm": K.ARM, "family": r["family"],
                "version": r["version"], "kind": r["kind"], "call": r["call"], "remaining": r["remaining"],
                "round": r["round"]}
        if PC.deadline_passed():
            P._mark(out, "deadline_cut", base, lock)  # noqa: SLF001
            return None
        P._mark(out, "started", base, lock)  # noqa: SLF001
        text = None
        try:
            client = Dry(inputs[r["id"]], route_of(r["id"])) if dry else L.ServerClient()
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

    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        return [x for x in ex.map(one, rows) if x is not None]


# ---- the bounded smoke -------------------------------------------------------------------------------------------------
def classify(p: dict) -> str:
    """`integrity` (stop at once), `acted` (the smoke passes), or `valid_no_act` (banked; the next state is tried)."""
    if p["error"] or not p["rebuild_ok"] or not p["first_request_is_the_frozen_render"] or not p["budget_ok"]:
        return "integrity"
    return "acted" if p["acted"] else "valid_no_act"


def smoke_states(sel: list[dict]) -> list[dict]:
    """The fresh smoke candidates: the next unspent states in frozen order after the carried one."""
    return queue(set(), sel)[: SMOKE_MAX - 1]


def stage_smoke(out: Path, dry: bool, shell: str, path: str = "act", carried: dict | None = None) -> dict:
    fr = PC.frozen_ok(FROZEN, GPC)
    if not fr["ok"]:
        raise SystemExit(f"BAIL: the frozen files differ from {fr['record']}: {fr['differ']}")
    sel = K.frozen_selection()["rows"]
    inputs = K.load_inputs()
    ren = json.loads(K.RENDERS.read_text())
    bad = K.check_messages(ren, inputs)
    if bad:
        raise SystemExit(f"BAIL: the first requests differ from the renders record: {bad[:4]}")
    carried = carried or pins()["carried"]
    if not (carried["integrity_ok"] and not carried["acted"] and carried["length_cut"]):
        raise SystemExit("BAIL: the carried draw is not a valid cap before acting")
    cands = smoke_states(sel)
    ids = [r["id"] for r in cands]
    states = [{"cont_id": carried["cont_id"], "carried": True, "outcome": "valid_no_act"}]
    f, _ = _paths(out)
    result, rc = None, 0
    for r in cands:
        run_states(out, [r], dry, shell, 1, route_of=lambda s: dry_route_for(s, path, ids, sel))
        got = {x["cont_id"]: x for x in _jl(f)}
        row = got.get(cid(r["id"]))
        logged = cid(r["id"]) in {x["cont_id"] for x in _jl(out / SUB / "cont_text.jsonl")}
        if row is None or ("error" not in row and not logged):
            result, rc = "a logging failure: the smoke state's row was not written", 1
            break
        p = P.smoke_row(row, ren["cells"][f"{r['id']}|{K.ARM}"]["messages_sha256"])
        c = classify(p)
        states.append({"cont_id": cid(r["id"]), "carried": False, "outcome": c, "checks": p})
        if c == "integrity":
            result, rc = "an integrity failure in the smoke", 1
            break
        if c == "acted":
            result = "passed"
            break
    if result is None:
        result, rc = STOP_REASON, 2
    res = {"smoke_ok": result == "passed", "result": result, "shell": shell, "frozen": fr, "states": states,
           "fresh_smoke_draws": len(states) - 1}
    (out / SUB / "smoke.json").write_text(json.dumps(res))
    print(">> c2 n coll resume smoke:", json.dumps({k: v for k, v in res.items() if k != "frozen"}), flush=True)
    if rc:
        print(f">> c2 n coll resume smoke stop: {result}", flush=True)
        raise SystemExit(rc)
    return res


# ---- the projection and the loops ---------------------------------------------------------------------------------------
def stage_project(out: Path) -> dict:
    f, _ = _paths(out)
    rem = len(queue(P._done(f)))  # noqa: SLF001
    rec = P2.projection(rem, time.time(), PC.deadline())
    (out / SUB / "projection.json").write_text(json.dumps(rec))
    print(">> c2 n coll resume projection:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the remaining continuations do not fit before the cut at the observed rate")
    return rec


def stage_loops(out: Path, dry: bool, shell: str, path: str = "act", concurrency: int = P2.CONCURRENCY) -> dict:
    sel = K.frozen_selection()["rows"]
    f, _ = _paths(out)
    todo = queue(P._done(f), sel)  # noqa: SLF001
    ids = [r["id"] for r in smoke_states(sel)]
    run_states(out, todo, dry, shell, 1 if dry else concurrency,
               route_of=lambda s: dry_route_for(s, path, ids, sel))
    rows = _jl(f)
    rec = {"continuations": len(rows), "errors": sum("error" in r for r in rows), "expected_fresh": len(sel) - 1,
           "concurrency": concurrency}
    print(">> c2 n coll resume loops:", json.dumps(rec), flush=True)
    return rec


# ---- the merge (the Mac) -------------------------------------------------------------------------------------------------
def merge(orig: Path = ORIG, resume: Path = RESUME, out: Path = MERGED, pin: dict | None = None) -> dict:
    """One carried row plus the resume's fresh rows, under the original ids and seeds, into `out`. Rejects a pin
    mismatch, a duplicate id, a missing id, a carried id in the resume, an id outside the selection, or a row whose
    state fields differ from the frozen selection."""
    pin = pin or pins()
    bad = check_pins(orig, pin)
    if bad:
        raise SystemExit(f"MERGE REFUSED: the original artifacts differ from their pins: {bad}")
    sel = {r["id"]: r for r in K.frozen_selection()["rows"]}
    want = {cid(i) for i in sel}
    o_rows = {r["cont_id"]: r for r in _jl(orig / SUB / "conts.jsonl")}
    r_rows = _jl(resume / SUB / "conts.jsonl")
    ids = [r["cont_id"] for r in r_rows]
    errs = []
    if set(o_rows) != {cid(CARRIED)}:
        errs.append("the original run must hold exactly the carried row")
    if cid(CARRIED) in ids:
        errs.append("the carried id was drawn again in the resume")
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        errs.append(f"duplicate ids: {len(dup)}")
    allid = set(ids) | set(o_rows)
    if allid - want:
        errs.append(f"ids outside the selection: {len(allid - want)}")
    if want - allid:
        errs.append(f"missing ids: {len(want - allid)}")
    for r in list(o_rows.values()) + r_rows:
        s = sel.get(r["state_id"])
        if s and any(r.get(k) != s[k] for k in ("family", "version", "kind", "call", "remaining", "round")):
            errs.append(f"a row's state fields differ from the selection: {r['cont_id']}")
            break
    if errs:
        raise SystemExit("MERGE REFUSED: " + "; ".join(errs))
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    for name in LEDGER:
        rows = [x for x in _jl(orig / SUB / name) if x["cont_id"] == cid(CARRIED)] + _jl(resume / SUB / name)
        (d / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    rec = {"rule": "GPC_PLAN.md §19.131 item 1: one carried draw plus the fresh draws (counts only)",
           "carried": 1, "fresh": len(r_rows), "total": len(r_rows) + 1, "selection": len(sel),
           "reconciles": len(r_rows) + 1 == len(sel)}
    (d / "merge.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def dry_orig(orig: Path, shell: str) -> dict:
    """The dry run's stand-in for the first session: the carried state run once with a cap before acting, and its
    smoke record written as the original smoke wrote it."""
    sel = K.frozen_selection()["rows"]
    r = next(x for x in sel if x["id"] == CARRIED)
    run_states(orig, [r], True, shell, 1, route_of=lambda s: "cap0", allow_carried=True)
    row = {x["cont_id"]: x for x in _jl(orig / SUB / "conts.jsonl")}[cid(CARRIED)]
    ren = json.loads(K.RENDERS.read_text())
    per = {cid(CARRIED): P.smoke_row(row, ren["cells"][f"{CARRIED}|{K.ARM}"]["messages_sha256"])}
    (orig / SUB / "smoke.json").write_text(json.dumps({"smoke_ok": P.smoke_ok(per), "continuations": per}))
    return per[cid(CARRIED)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pins", "smoke", "project", "loops", "merge", "dry-orig"])
    ap.add_argument("--merged", type=Path, default=MERGED)
    ap.add_argument("--out", type=Path, default=RESUME)
    ap.add_argument("--orig", type=Path, default=ORIG)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-path", choices=DRY_PATHS, default="act")
    ap.add_argument("--carried-from", type=Path, default=None, help="the dry run's stand-in original run")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    if a.stage == "pins":
        PINS.write_text(json.dumps(pins_record(a.orig), indent=1) + "\n")
        print(">> pins written")
    elif a.stage == "smoke":
        carried = carried_facts(a.carried_from) if a.carried_from else None
        stage_smoke(a.out, a.dry_run, shell, a.dry_path, carried)
    elif a.stage == "project":
        stage_project(a.out)
    elif a.stage == "loops":
        stage_loops(a.out, a.dry_run, shell, a.dry_path)
    elif a.stage == "dry-orig":
        print(">> dry original:", json.dumps(dry_orig(a.orig, shell)))
    else:
        pin = pins_record(a.orig) if a.dry_run else None
        print(">> merge:", json.dumps(merge(a.orig, a.out, a.merged, pin)))


if __name__ == "__main__":
    main()
