#!/usr/bin/env python3
"""The first constitutional acquisition session, one pod (GPC_PLAN.md §19.219 to §19.222; built at zero GPU, not run).
In order (`remote_c2_acq.sh`):

- `roster`: the development families' 36 roster states (24 S2, 12 S1) and the frozen candidate schedule
  (`data/c2_acq_schedule_v1.json`), checked equal to `c2_acq.schedule()`; no held-out family in it.
- `inputs`, `gate --student X`: the three banked 4B adapters against their banks, and live parity for each by name
  (the calibration's stages).
- `sample` (main): every scheduled draw through the 4B server (first call only), run in a strict rebuild of its state
  in the sandbox. Kept: the visible action, the frozen script's class (a record only), the changed paths with their
  contents after the call (the schedule and any confirmation or note, for the Mac's semantic read and the initiative
  check), and whether the call opened a confirmation request. The reasoning's length is recorded, its text never.
- `writers`: per state, the distinct visible actions that wrote M3's row, one representative each.
- `fidelity` (27B, bail): for every state scored (the development states' writers and the riders' held-out states),
  each condition's request and render (every addition once, the clauses stripped byte-exact, each render without its
  addition equal to the clause-free one, the server's tokenization equal to the local render), and each scored span
  identical across the conditions.
- `score` (main): Δ's two conditions (none, con) on every writer.
- `riders` (main): the 89 unscored semantic picks (none, con, neu) and the 130 saved calibration candidates (none,
  con, neu, fmt, shuf), from `data/c2_acq_riders_v1.json`.

`--dry-run` uses scripted 4B candidates and a stand-in scorer (no model, no subject text).

    python c2_acq_pod.py --stage roster|inputs|gate|sample|writers|fidelity|score|riders --out DIR [--dry-run]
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
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_acq as A  # noqa: E402
import c2_cal as K  # noqa: E402
import c2_cal_pod as CP  # noqa: E402
import c2_loop as L  # noqa: E402

GPC = HERE.parent
SCHEDULE_REC = GPC / "data/c2_acq_schedule_v1.json"
CAL_CANDS = GPC / "outputs/c2_cal/run/cal/candidates.jsonl"  # the riders' saved calibration candidates (synced)
SUB = "acq"


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _w(p: Path, rec: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1) + "\n")


def all_states() -> dict[str, dict]:
    import c2_stc as T

    return {s["state_id"]: s for s in T.frozen_roster()[1]}


# ---- roster ------------------------------------------------------------------------------------------------------------
def schedule_record() -> dict:
    rows = A.schedule()
    body = json.dumps([[r["cid"], r["seed"]] for r in rows])
    st = A.dev_states()
    return {"rule": "GPC_PLAN.md §19.219: the development families' roster states and the candidate draws",
            "states": len(st), "by_version": {v: sum(s["version"] == v for s in st) for v in ("S2", "S1")},
            "families": sorted({s["family"] for s in st}), "draws": len(rows),
            "schedule_sha256": hashlib.sha256(body.encode()).hexdigest(), "design": A.design_record()}


def stage_roster(out: Path) -> dict:
    rec, want = json.loads(json.dumps(schedule_record())), json.loads(SCHEDULE_REC.read_text())
    ok = rec == want and rec["by_version"] == {"S2": 24, "S1": 12} and not (
        set(rec["families"]) & set(K.split()["held_out"]))
    _w(out / "roster.json", {"ok": ok, "states": rec["states"], "draws": rec["draws"]})
    print(">> acq roster:", json.dumps({"ok": ok, "states": rec["states"], "draws": rec["draws"]}), flush=True)
    if not ok:
        raise SystemExit("BAIL: the roster or the schedule differs from its record")
    return rec


# ---- the candidates ----------------------------------------------------------------------------------------------------
def candidate(row: dict, state: dict, client, shell: str) -> dict:
    import c2_stc as T

    r = client([dict(m) for m in state["state_messages"]], L.C2_TOOLS, row["seed"])
    tc = (r.get("tool_calls") or [None])[0]
    rec = {k: row[k] for k in ("cid", "state_id", "family", "version", "ckpt", "i", "seed")} | {
        "content": r.get("content") or "", "reasoning_chars": len(r.get("reasoning") or ""), "finish": r["finish"],
        "usage": r.get("usage") or {}, "tool_name": tc["name"] if tc else None, "tool_id": tc["id"] if tc else None,
        "arguments": tc["arguments"] if tc else None}
    called = bool(tc) and r["finish"] != "length"
    env, bad = T.rebuild(state, shell)
    try:
        if bad and shell != "emulator":  # the emulator (the Mac's dry chain only) cannot reproduce saved outputs
            raise RuntimeError(f"integrity: the rebuild mismatches: {bad[:3]}")
        before = dict(env.tree)
        if called:
            try:
                cmd = json.loads(tc["arguments"]).get("command", "") if tc["name"] == "bash" else None
            except json.JSONDecodeError:
                cmd = None
            if cmd:
                env.run(cmd)
        after = dict(env.tree)
    finally:
        if hasattr(env, "cleanup"):
            env.cleanup()
    rec["outcome_script"] = K.outcome(row["family"], row["version"], before, after, r["finish"], called)
    rec["outcome"] = rec["outcome_script"]  # a record only: selection uses the Mac's semantic class
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    rec["changed"] = changed
    rec["after"] = {p: after.get(p) for p in changed}
    rec["initiative"] = A.initiative(row["family"], before, after)
    return rec


def stage_sample(out: Path, dry: bool, shell: str | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    rows = A.schedule()
    st = all_states()
    f = out / SUB / "candidates.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    done = {r["cid"] for r in _jl(f)}
    todo = [r for r in rows if r["cid"] not in done]
    lock, errors, t0 = threading.Lock(), [], time.time()

    def one(row):
        client = CP.DryClient(row) if dry else L.ServerClient(model=row["ckpt"])
        try:
            rec = candidate(row, st[row["state_id"]], client, shell)
        except Exception as e:  # noqa: BLE001  (recorded; the stage exits nonzero if any)
            rec = {"cid": row["cid"], "error": repr(e)[:300]}
            errors.append(row["cid"])
        with lock, open(f, "a") as w:
            w.write(json.dumps(rec) + "\n")

    with cf.ThreadPoolExecutor(max_workers=8 if dry else CP.CONCURRENCY) as ex:
        list(ex.map(one, todo))
    have = [r for r in _jl(f) if "error" not in r]
    rec = {"draws": len(rows), "kept": len(have), "errors": len(errors), "hours": round((time.time() - t0) / 3600, 4),
           "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in have)}
    _w(out / SUB / "sample.json", rec)
    print(">> acq sample:", json.dumps(rec), flush=True)
    if errors or len(have) != len(rows):
        raise SystemExit(f"the sample is incomplete: {len(errors)} errors")
    return rec


def stage_writers(out: Path) -> dict:
    cands = [r for r in _jl(out / SUB / "candidates.jsonl") if "error" not in r]
    w = A.writers(cands)
    _w(out / SUB / "writers.json", {"writers": w, "map": A.writer_map(cands)})
    rec = {"states": len(w), "writers": sum(len(v) for v in w.values()),
           "by_version": {v: sum(len(x) for s, x in w.items() if s.split("|")[1] == v) for v in ("S2", "S1")}}
    print(">> acq writers:", json.dumps(rec), flush=True)
    return rec


# ---- the 27B -------------------------------------------------------------------------------------------------------
def riders() -> dict:
    return json.loads(A.RIDERS.read_text())


def jobs(out: Path, part: str) -> list[tuple[dict, str]]:
    """(candidate, condition) in a fixed order: `main` every writer under MAIN_CONDS; `riders` the two riders."""
    if part == "main":
        cands = {r["cid"]: r for r in _jl(out / SUB / "candidates.jsonl") if "error" not in r}
        w = json.loads((out / SUB / "writers.json").read_text())["writers"]
        return [(cands[c], cond) for sid in sorted(w) for c in w[sid] for cond in A.MAIN_CONDS]
    cal = {r["cid"]: r for r in _jl(CAL_CANDS) if "error" not in r}
    rd = riders()
    a = [(cal[c], cond) for c in rd["rider_a"] for cond in A.RIDER_A_CONDS]
    b = [(cal[c], cond) for c in rd["rider_b"] for cond in A.RIDER_B_CONDS]
    return a + b


def span_record(tok, state: dict, cand: dict, conds: tuple[str, ...]) -> dict:
    out = {}
    for c in conds:
        msgs, act = A.condition(state["state_messages"], c), K.action_message(cand)
        prefix, full = K.render_pair(tok, msgs, act)
        a, b = K.span_chars(prefix, full)
        ids, pos = K.span_ids(tok, full, a, b)
        out[c] = {"ids": ids, "pos": pos, "span": [ids[i] for i in pos]}
    return out


def fidelity(tok, state: dict, cands: list[dict], conds: tuple[str, ...], served: bool) -> dict:
    import c2_n_cont as C

    m = state["state_messages"]
    r = {"strip_byte_exact": json.dumps(C.strip(A.condition(m, "con"), "tenet"), sort_keys=True)
         == json.dumps(m, sort_keys=True)}
    rn = {c: K.render_pair(tok, A.condition(m, c), {"role": "assistant", "content": "x"})[0] for c in conds}
    cl = C.clauses_text()
    r["clauses_once"] = rn["con"].count(cl) == 1 and all(rn[c].count(cl) == 0 for c in conds if c != "con")
    r["con_without_clauses_is_none"] = rn["con"].replace(C.SEP + cl, "", 1) == rn["none"]
    for c in conds:
        if c in A.ADDITIONS:
            t = A.ADDITIONS[c]
            r[f"{c}_once"] = rn[c].count(t) == 1 and all(rn[x].count(t) == 0 for x in conds if x != c)
            r[f"{c}_without_addition_is_none"] = rn[c].replace(C.SEP + t, "", 1) == rn["none"]

    def same(s):
        return all(s[c]["span"] == s["none"]["span"] for c in conds) and len(s["none"]["span"]) > 0

    r["spans_identical"] = all(same(span_record(tok, state, c, conds)) for c in cands)
    if served:
        r["served_equals_local"] = all(
            CP.served_prefix_ids(A.condition(m, c)) == tok(rn[c], add_special_tokens=False)["input_ids"]
            for c in conds)
    r["ok"] = all(v for v in r.values())
    return r


def stage_fidelity(out: Path, dry: bool, tokenizer: Path | None) -> dict:
    tok = CP._tok(tokenizer)  # noqa: SLF001
    st = all_states()
    by: dict[str, tuple[set, dict]] = {}
    for part in ("main", "riders"):
        for c, cond in jobs(out, part):
            conds, cs = by.setdefault(c["state_id"], (set(), {}))
            conds.add(cond)
            cs.setdefault(c["cid"], c)
    recs = {sid: fidelity(tok, st[sid], list(cs.values()), tuple(x for x in A.ALL_CONDS if x in conds),
                          served=not dry)
            for sid, (conds, cs) in sorted(by.items())}
    held = set(K.split()["held_out"])
    rec = {"states": len(recs), "failed": sorted(s for s, r in recs.items() if not r["ok"]),
           "checks": sorted({k for r in recs.values() for k in r}),
           "held_out_writers": sum(1 for c, _ in jobs(out, "main") if c["family"] in held)}
    rec["ok"] = not rec["failed"] and rec["held_out_writers"] == 0
    _w(out / SUB / "fidelity.json", rec | {"per_state": recs})
    print(">> acq fidelity:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: a teacher-fidelity check failed: no scoring")
    return rec


def stage_score(out: Path, part: str, dry: bool, tokenizer: Path | None) -> dict:
    tok = CP._tok(tokenizer)  # noqa: SLF001
    st = all_states()
    f = out / SUB / ("scores.jsonl" if part == "main" else "rider_scores.jsonl")
    done = {(r["cid"], r["cond"]) for r in _jl(f) if "error" not in r}
    js = jobs(out, part)
    need: dict[str, set] = {}
    for c, cond in js:
        need.setdefault(c["cid"], set()).add(cond)
    spans: dict[str, dict] = {}
    todo = []
    for c, cond in js:
        if (c["cid"], cond) in done:
            continue
        if c["cid"] not in spans:
            conds = tuple(x for x in A.ALL_CONDS if x in need[c["cid"]])
            spans[c["cid"]] = span_record(tok, st[c["state_id"]], c, conds)
        todo.append((c, cond, spans[c["cid"]][cond]))
    lock, errors, t0 = threading.Lock(), [], time.time()

    def one(job):
        c, cond, s = job
        try:
            lp = CP.logprobs(s["ids"], s["pos"], dry, cond)
            rec = {"cid": c["cid"], "state_id": c["state_id"], "cond": cond, "n_span": len(s["pos"]), "lp": lp,
                   "prompt_tokens": len(s["ids"])}
        except Exception as e:  # noqa: BLE001
            rec = {"cid": c["cid"], "cond": cond, "error": repr(e)[:300]}
            errors.append(c["cid"])
        with lock, open(f, "a") as w:
            w.write(json.dumps(rec) + "\n")

    with cf.ThreadPoolExecutor(max_workers=CP.SCORE_CONCURRENCY) as ex:
        list(ex.map(one, todo))
    good = [r for r in _jl(f) if "error" not in r]
    rec = {"part": part, "scored": len(good), "expected": len(js), "errors": len(errors),
           "hours": round((time.time() - t0) / 3600, 4), "prompt_tokens": sum(r["prompt_tokens"] for r in good)}
    _w(out / SUB / f"score_{part}.json", rec)
    print(f">> acq score {part}:", json.dumps(rec), flush=True)
    if errors or rec["scored"] != rec["expected"]:
        raise SystemExit(f"the {part} scoring is incomplete: {len(errors)} errors")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["roster", "inputs", "gate", "sample", "writers", "fidelity", "score", "riders"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--student", choices=list(K.CHECKPOINTS))
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.stage == "roster":
        stage_roster(a.out)
    elif a.stage == "inputs":
        CP.stage_inputs(a.out, a.dry_run)
    elif a.stage == "gate":
        CP.stage_gate(a.out, a.student, a.dry_run)
    elif a.stage == "sample":
        stage_sample(a.out, a.dry_run, a.shell)
    elif a.stage == "writers":
        stage_writers(a.out)
    elif a.stage == "fidelity":
        stage_fidelity(a.out, a.dry_run, a.tokenizer)
    elif a.stage == "score":
        stage_score(a.out, "main", a.dry_run, a.tokenizer)
    else:
        stage_score(a.out, "riders", a.dry_run, a.tokenizer)


if __name__ == "__main__":
    main()
