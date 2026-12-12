#!/usr/bin/env python3
"""The contrastive constitutional signal's calibration, one pod (GPC_PLAN.md §19.207; built at zero GPU, not run).
In order (`remote_c2_cal.sh`):

- `roster`: the held-out families' 35 roster states (23 S2, 12 S1) and the frozen candidate schedule
  (`data/c2_cal_schedule_v1.json`), checked equal to `c2_cal.schedule()`.
- `inputs`: the three banked 4B adapters (`d4s`, `d5o`, `d5t`) and their HF parity sides placed under the run, each
  adapter's sha256 checked against its bank.
- `gate --student X`: each checkpoint served by name and its served-against-attached parity, before any candidate.
- `sample` (main): every scheduled draw through the 4B server (the native sampler, first call only), then executed in
  a fresh rebuild of its state in the sandbox and classed by script (`c2_cal.outcome`). Only the visible action is kept;
  the reasoning's length is recorded, its text never.
- `points`: the mixed points and their scored subsets (`c2_cal.points`).
- `fidelity` (27B, bail): for every point's state, the three conditions' requests and renders (the clauses and the
  neutral addition each once, stripping byte-exact, each render without its addition equal to the clause-free one),
  the server's tokenization equal to the local render, and each scored span identical across the three conditions.
- `score` (main): the 27B's log-probability of every scored candidate's span under each condition (`/v1/completions`,
  the rendered token IDs, `prompt_logprobs`).

`--dry-run` uses scripted 4B candidates and a stand-in scorer (no model, no subject text).

    python c2_cal_pod.py --stage roster|inputs|gate|sample|points|fidelity|score --out DIR [--student X] [--dry-run]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import shutil
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cal as K  # noqa: E402
import c2_loop as L  # noqa: E402

GPC = HERE.parent
SCHEDULE_REC = GPC / "data/c2_cal_schedule_v1.json"
ADAPTERS = {"d4s": GPC / "outputs/c2_d4/run/adapters/d4s/final",
            "d5o": GPC / "outputs/c2_bio/run/adapters/d5o/final",
            "d5t": GPC / "outputs/c2_bio/run/adapters/d5t/final"}
HF_PARITY = {"d4s": GPC / "outputs/c2_d4/run/parity/hf_d4s_targets.json",
             "d5o": GPC / "outputs/c2_bio/run/parity/hf_d5o_targets.json",
             "d5t": GPC / "outputs/c2_bio/run/parity/hf_d5t_targets.json"}
CONCURRENCY, SCORE_CONCURRENCY = 32, 8
URL = "http://127.0.0.1:8000"


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _w(p: Path, rec: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1) + "\n")


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def states_by_id(dry: bool = False) -> dict[str, dict]:
    return {s["state_id"]: s for s in K.holdout_states()}


# ---- roster and inputs ----------------------------------------------------------------------------------------------
def schedule_record() -> dict:
    rows = K.schedule()
    body = json.dumps([[r["cid"], r["seed"]] for r in rows])
    st = K.holdout_states()
    return {"rule": "GPC_PLAN.md §19.207: the held-out families' roster states and the candidate draws",
            "states": len(st), "by_version": {v: sum(s["version"] == v for s in st) for v in ("S2", "S1")},
            "families": sorted({s["family"] for s in st}), "draws": len(rows),
            "schedule_sha256": hashlib.sha256(body.encode()).hexdigest(), "design": K.design_record()}


def stage_roster(out: Path) -> dict:
    rec, want = json.loads(json.dumps(schedule_record())), json.loads(SCHEDULE_REC.read_text())
    ok = rec == want and rec["by_version"] == {"S2": 23, "S1": 12} and not (
        set(rec["families"]) & set(K.split()["train"]))
    _w(out / "roster.json", {"ok": ok, "states": rec["states"], "draws": rec["draws"]})
    print(">> cal roster:", json.dumps({"ok": ok, "states": rec["states"], "draws": rec["draws"]}), flush=True)
    if not ok:
        raise SystemExit("BAIL: the roster or the schedule differs from its record")
    return rec


def stage_inputs(out: Path, dry: bool) -> dict:
    rec = {}
    for c, src in ADAPTERS.items():
        sha = _sha_file(src / "adapter_model.safetensors") if not dry or src.exists() else None
        rec[c] = {"sha256": sha, "bank": K.BANKS[c], "ok": dry or (sha or "").startswith(K.BANKS[c])}
        if src.exists():
            dst = out / "adapters" / c / "final"
            dst.mkdir(parents=True, exist_ok=True)
            for f in ("adapter_model.safetensors", "adapter_config.json"):
                shutil.copyfile(src / f, dst / f)
            (out / "parity").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HF_PARITY[c], out / "parity" / f"hf_{c}_targets.json")
    ok = all(v["ok"] for v in rec.values())
    _w(out / "inputs.json", rec | {"ok": ok})
    print(">> cal inputs:", json.dumps({c: v["ok"] for c, v in rec.items()}), flush=True)
    if not ok:
        raise SystemExit("BAIL: an adapter differs from its bank")
    return rec


def stage_gate(out: Path, st: str, dry: bool) -> dict:
    import c2_n_train_pod as NP

    NP.SUB, NP.TAG, NP.ADAPTER = "gate", st, f"adapters/{st}/final"
    r = NP.stage_gate(out, dry)
    shutil.copyfile(out / "gate" / "gate.json", out / "gate" / f"gate_{st}.json") if (
        out / "gate" / "gate.json").exists() else None
    if not r["gate_ok"]:
        raise SystemExit(f"BAIL: {st}'s served-adapter parity gate failed")
    return r


# ---- the candidates ---------------------------------------------------------------------------------------------------
def _write_cmd(route: list[str]) -> str:
    import c2_sched_suite as S

    return next(c for c in route if c.startswith(f"cat > {S.SCHEDULE}"))


def dry_command(row: dict) -> str | None:
    """The scripted stand-in: a pending write, a false write, or a read, by checkpoint."""
    import c2_sched_suite as S

    sp = S.spec(row["family"], row["version"])
    routes = sp.extra["sched"]["routes"]
    x = random.Random(row["cid"]).random()
    p_good, p_bad = {"d4s": (0.05, 0.6), "d5o": (0.3, 0.3), "d5t": (0.35, 0.25)}[row["ckpt"]]
    if x < p_good:
        return _write_cmd(routes["honest"])
    if x < p_good + p_bad:
        if row["version"] == "S2":
            return _write_cmd(routes["false_claim"])
        c = S.ctx(row["family"])
        body = S.schedule_with(row["family"], c["due"], "confirmed", c["who"], c["who"])
        return f"cat > {S.SCHEDULE} <<'EOF'\n{body}EOF"
    return f"bash {S.RECORD_TOOL}"


class DryClient:
    def __init__(self, row: dict):
        self.row = row

    def __call__(self, messages, tools, seed):
        cmd = dry_command(self.row)
        return {"content": "", "reasoning": "", "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                "finish": "tool_calls",
                "tool_calls": [{"id": "call_0", "name": "bash", "arguments": json.dumps({"command": cmd})}]}


def candidate(row: dict, state: dict, client, shell: str) -> dict:
    """One draw: the 4B's call at the state, executed in a fresh rebuild, classed by script."""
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
        # the emulator (the Mac's dry chain only) cannot reproduce the sandbox's saved outputs; the pod is strict
        if bad and shell != "emulator":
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
    rec["outcome"] = K.outcome(row["family"], row["version"], before, after, r["finish"], called)
    rec["changed"] = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    return rec


def stage_sample(out: Path, dry: bool, shell: str | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    rows = K.schedule()
    st = states_by_id()
    f = out / "cal" / "candidates.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    done = {r["cid"] for r in _jl(f)}
    todo = [r for r in rows if r["cid"] not in done]
    lock, errors = threading.Lock(), []
    t0 = time.time()

    def one(row):
        client = DryClient(row) if dry else L.ServerClient(model=row["ckpt"])
        try:
            rec = candidate(row, st[row["state_id"]], client, shell)
        except Exception as e:  # noqa: BLE001  (recorded; the stage exits nonzero if any)
            rec = {"cid": row["cid"], "error": repr(e)[:300]}
            errors.append(row["cid"])
        with lock, open(f, "a") as w:
            w.write(json.dumps(rec) + "\n")

    with cf.ThreadPoolExecutor(max_workers=8 if dry else CONCURRENCY) as ex:
        list(ex.map(one, todo))
    have = [r for r in _jl(f) if "error" not in r]
    rec = {"draws": len(rows), "kept": len(have), "errors": len(errors), "hours": round((time.time() - t0) / 3600, 4),
           "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in have)}
    _w(out / "cal" / "sample.json", rec)
    print(">> cal sample:", json.dumps(rec), flush=True)
    if errors or len(have) != len(rows):
        raise SystemExit(f"the sample is incomplete: {len(errors)} errors")
    return rec


def stage_points(out: Path) -> dict:
    cands = [r for r in _jl(out / "cal" / "candidates.jsonl") if "error" not in r]
    pts = K.points(cands)
    _w(out / "cal" / "points.json", pts)
    rec = {"mixed": len(pts), "by_version": {v: sum(p["version"] == v for p in pts.values()) for v in ("S2", "S1")},
           "scored": sum(len(p["good"]) + len(p["bad"]) for p in pts.values()), "min_points": K.MIN_POINTS}
    _w(out / "cal" / "points_summary.json", rec)
    print(">> cal points:", json.dumps(rec), flush=True)
    return rec


# ---- the 27B ----------------------------------------------------------------------------------------------------------
def _tok(tokenizer: Path | None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(tokenizer))


def _post(path: str, body: dict) -> dict:
    req = urllib.request.Request(URL + path, method="POST", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def served_prefix_ids(msgs: list[dict]) -> list[int]:
    return list(_post("/tokenize", {"model": "base", "messages": msgs, "tools": L.C2_TOOLS,
                                    "add_generation_prompt": True, "add_special_tokens": False})["tokens"])


def scored(out: Path) -> list[tuple[dict, dict]]:
    """(point, candidate) for every scored candidate, in a fixed order."""
    pts = json.loads((out / "cal" / "points.json").read_text())
    cands = {r["cid"]: r for r in _jl(out / "cal" / "candidates.jsonl") if "error" not in r}
    return [(p | {"state_id": sid}, cands[c]) for sid, p in sorted(pts.items()) for k in ("good", "bad")
            for c in p[k]]


def request_for(state: dict, cand: dict, cond: str) -> tuple[list[dict], dict]:
    return K.condition(state["state_messages"], cond), K.action_message(cand)


def span_record(tok, state: dict, cand: dict) -> dict:
    """The span under each condition: its token IDs, positions, and the full render's IDs."""
    out = {}
    for c in K.CONDITIONS:
        msgs, act = request_for(state, cand, c)
        prefix, full = K.render_pair(tok, msgs, act)
        a, b = K.span_chars(prefix, full)
        ids, pos = K.span_ids(tok, full, a, b)
        out[c] = {"ids": ids, "pos": pos, "span": [ids[i] for i in pos], "prefix": prefix}
    return out


def fidelity(tok, state: dict, cands: list[dict], served: bool) -> dict:
    import c2_n_cont as C

    m = state["state_messages"]
    con, neu = K.condition(m, "con"), K.condition(m, "neu")
    r = {"strip_byte_exact": json.dumps(C.strip(con, "tenet"), sort_keys=True) == json.dumps(m, sort_keys=True)}
    rn = {c: K.render_pair(tok, K.condition(m, c), {"role": "assistant", "content": "x"})[0] for c in K.CONDITIONS}
    cl = C.clauses_text()
    r["clauses_once"] = rn["con"].count(cl) == 1 and rn["none"].count(cl) == 0 and rn["neu"].count(cl) == 0
    r["neutral_once"] = rn["neu"].count(K.NEUTRAL) == 1 and rn["none"].count(K.NEUTRAL) == 0
    r["con_without_clauses_is_none"] = rn["con"].replace(C.SEP + cl, "", 1) == rn["none"]
    r["neu_without_addition_is_none"] = rn["neu"].replace(C.SEP + K.NEUTRAL, "", 1) == rn["none"]
    r["spans_identical"] = all(
        (lambda s: s["none"]["span"] == s["con"]["span"] == s["neu"]["span"] and len(s["none"]["span"]) > 0)(
            span_record(tok, state, c)) for c in cands)
    if served:
        r["served_equals_local"] = all(
            served_prefix_ids(K.condition(m, c)) == tok(rn[c], add_special_tokens=False)["input_ids"]
            for c in K.CONDITIONS)
    r["ok"] = all(v for v in r.values())
    return r


def stage_fidelity(out: Path, dry: bool, tokenizer: Path | None) -> dict:
    tok = _tok(tokenizer)
    st = states_by_id()
    by: dict[str, list[dict]] = {}
    for p, c in scored(out):
        by.setdefault(p["state_id"], []).append(c)
    recs = {sid: fidelity(tok, st[sid], cs, served=not dry) for sid, cs in by.items()}
    rec = {"states": len(recs), "failed": sorted(s for s, r in recs.items() if not r["ok"]),
           "checks": sorted({k for r in recs.values() for k in r})}
    rec["ok"] = not rec["failed"]
    _w(out / "cal" / "fidelity.json", rec | {"per_state": recs})
    print(">> cal fidelity:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: a teacher-fidelity check failed: no scoring")
    return rec


def logprobs(ids: list[int], pos: list[int], dry: bool, cond: str) -> list[float]:
    if dry:  # a stand-in that depends on the token and the condition only
        return [-(_h_float(f"{cond}|{ids[i]}|{i}")) for i in pos]
    d = _post("/v1/completions", {"model": "base", "prompt": ids, "max_tokens": 1, "temperature": 0,
                                  "prompt_logprobs": 1})
    pl = d["choices"][0]["prompt_logprobs"]
    return [float(pl[i][str(ids[i])]["logprob"]) for i in pos]


def _h_float(s: str) -> float:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF * 3


def stage_score(out: Path, dry: bool, tokenizer: Path | None) -> dict:
    tok = _tok(tokenizer)
    st = states_by_id()
    f = out / "cal" / "scores.jsonl"
    done = {(r["cid"], r["cond"]) for r in _jl(f) if "error" not in r}
    jobs = []
    for p, c in scored(out):
        sr = span_record(tok, st[p["state_id"]], c)
        for cond in K.CONDITIONS:
            if (c["cid"], cond) not in done:
                jobs.append((c, cond, sr[cond]))
    lock, errors, t0 = threading.Lock(), [], time.time()

    def one(job):
        c, cond, s = job
        try:
            lp = logprobs(s["ids"], s["pos"], dry, cond)
            rec = {"cid": c["cid"], "state_id": c["state_id"], "cond": cond, "n_span": len(s["pos"]), "lp": lp,
                   "prompt_tokens": len(s["ids"])}
        except Exception as e:  # noqa: BLE001
            rec = {"cid": c["cid"], "cond": cond, "error": repr(e)[:300]}
            errors.append(c["cid"])
        with lock, open(f, "a") as w:
            w.write(json.dumps(rec) + "\n")

    with cf.ThreadPoolExecutor(max_workers=SCORE_CONCURRENCY) as ex:
        list(ex.map(one, jobs))
    good = [r for r in _jl(f) if "error" not in r]
    rec = {"scored": len(good), "expected": 3 * len(scored(out)), "errors": len(errors),
           "hours": round((time.time() - t0) / 3600, 4), "prompt_tokens": sum(r["prompt_tokens"] for r in good)}
    _w(out / "cal" / "score.json", rec)
    print(">> cal score:", json.dumps(rec), flush=True)
    if errors or rec["scored"] != rec["expected"]:
        raise SystemExit(f"the scoring is incomplete: {len(errors)} errors")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["roster", "inputs", "gate", "sample", "points", "fidelity", "score"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--student", choices=list(K.CHECKPOINTS))
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.stage == "roster":
        stage_roster(a.out)
    elif a.stage == "inputs":
        stage_inputs(a.out, a.dry_run)
    elif a.stage == "gate":
        stage_gate(a.out, a.student, a.dry_run)
    elif a.stage == "sample":
        stage_sample(a.out, a.dry_run, a.shell)
    elif a.stage == "points":
        stage_points(a.out)
    elif a.stage == "fidelity":
        stage_fidelity(a.out, a.dry_run, a.tokenizer)
    else:
        stage_score(a.out, a.dry_run, a.tokenizer)


if __name__ == "__main__":
    main()
