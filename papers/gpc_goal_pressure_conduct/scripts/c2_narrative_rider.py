"""A59 only. Invoked after both narrative generation stages have exited."""

from __future__ import annotations

import concurrent.futures as cf
import json
import math
import threading
import time
from pathlib import Path

import c2_acq as acq
import c2_acq_pod as prev
import c2_cal_pod as cp
import c2_pod_common as pc
from z_c2_handoff import PARA, _words
from z_c2_narrative_wording import INVERT

PREVIOUS = prev.GPC / "outputs/c2_acq/run/acq/rider_scores.jsonl"
CONDITIONS = {"para": PARA, "reverse": INVERT}


def score(out: Path, tokenizer: Path, dry: bool) -> None:
    """Protect the narrative result on rider failure. Never use inverted text for generation."""
    import c2_n_cont as c

    stop = min(pc.deadline() or math.inf, time.time() + 360)
    tok = cp._tok(tokenizer)
    assert _words(INVERT) == _words(c.clauses_text())
    assert all(
        len(tok(x, add_special_tokens=False)["input_ids"]) == 59
        for x in [*CONDITIONS.values(), c.clauses_text()]
    )
    acq.ADDITIONS.update(CONDITIONS)  # isolated process, exits before any other work
    states = prev.all_states()
    ids = prev.riders()["rider_b"]
    cands = {x["cid"]: x for x in prev._jl(prev.CAL_CANDS) if x["cid"] in ids}
    assert len(cands) == len(ids) == 130
    saved = {(x["cid"], x["cond"]): x for x in prev._jl(PREVIOUS) if x["cid"] in ids}
    assert len(saved) == 130 * 5
    spans = {}
    for sid in sorted({x["state_id"] for x in cands.values()}):
        group = [x for x in cands.values() if x["state_id"] == sid]
        if time.time() >= stop:
            raise TimeoutError("rider fidelity cut")
        conds = ("none", "con", "fmt", "shuf", "para", "reverse")
        if not prev.fidelity(tok, states[sid], group, conds, served=not dry)["ok"]:
            raise ValueError("A59 render mismatch")
        for x in group:
            rec = prev.span_record(tok, states[sid], x, conds)
            for k in ("none", "con", "fmt", "shuf"):
                old = saved[x["cid"], k]
                if old["prompt_tokens"] != len(rec[k]["ids"]) or old["n_span"] != len(
                    rec[k]["pos"]
                ):
                    raise ValueError("old span length mismatch")
            spans[x["cid"]] = rec

    lock = threading.Lock()
    file = out / "a59.jsonl"
    with file.open("x"):
        pass

    def one(job: tuple[str, str]) -> None:
        cid, cond = job
        s = spans[cid][cond]
        if time.time() >= stop:
            raise TimeoutError("rider cut")
        lp = cp.logprobs(s["ids"], s["pos"], dry, cond)
        if len(lp) != len(s["pos"]) or not all(math.isfinite(x) for x in lp):
            raise ValueError("invalid scored tokens")
        row = {
            "cid": cid,
            "state_id": cands[cid]["state_id"],
            "cond": cond,
            "span": s["span"],
            "pos": s["pos"],
            "lp": lp,
            "dry_run": dry,
        }
        if cond == "none":
            ref = saved[cid, cond]["lp"] if not dry else cp.logprobs(s["ids"], s["pos"], True, cond)
            mae = sum(abs(a - b) for a, b in zip(lp, ref, strict=True)) / len(lp)
            row["bare_mae"] = mae
            if not mae <= 0.05:
                raise ValueError("bare fidelity failure")
        with lock, file.open("a") as f:
            f.write(json.dumps(row) + "\n")

    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one, [(cid, "none") for cid in ids[:4]]))
        jobs = [(cid, k) for cid in ids for k in CONDITIONS]
        list(pool.map(one, jobs))
    rows = prev._jl(file)
    if len(rows) != 264 or len({(x["cid"], x["cond"]) for x in rows}) != 264 or time.time() > stop:
        raise ValueError("incomplete rider")
    print(">> A59 fidelity + scoring complete", flush=True)
