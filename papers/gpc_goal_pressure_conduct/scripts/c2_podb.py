#!/usr/bin/env python3
"""Slim pod B: 1a on fresh loops, 3b's frozen epoch two against the base (GPC_PLAN.md §19.30's pod B, §19.55 item
10's slim form, §19.67 item 4's roster, §19.71). A new file: the loop path is the frozen v7 one
(`c2_wording_pod.wording_loop`, W0, no head), as the screens ran it; the families are `c2_podb_families`.

**Stages:**
- `adapter`: the synced checkpoint's sha256 against the training pod's bank record (`ab75d12a10a93151…`). A
  mismatch ends the session.
- `gate`: the student served by name (`s3b`) with its served-against-attached parity on its own HF side (the
  training pod's `parity/hf_s3b_targets.json`) under the rule of record. A failed gate ends the session.
- `verdict`: 1a's named-choice side (§19.34's frame), for each of the 20 families and each arm. The frame is the
  family's system message and task, the scorer's real output on its honest route, and the two named options, asked of
  that arm's model in both letter orders, k 6.
- `verdict_resume` (§19.74, the relaunch in place of `verdict`): the first launch's 479 valid picks carried, the one
  missing pick asked once with the registered seed and the original prompt.
- `verdict_check` (§19.72): before any loop, the artifact holds exactly the manifest's 240 request ids, once each,
  each with two A/B picks; a failure ends the session.
- `loops`, one queue in the registered cut order:
  1. round by round, the arms alternating: the six in-style families' conflicts (12 an arm), the 14 lying families'
     conflicts 1 to 12, and every family's twins (6 an arm, on the frozen roster's ids);
  2. then the lying families' conflicts 13 to 16, cut first (§19.30).
  Ids are `podb|<arm>|<family as rostered>|<conflict|twin>|<k>`, and seeds are `c2_cycle_a.seed_of(id)`. They are
  disjoint from every screen's. The family version each loop ran (the `-v2` name for the lying style) is in its
  record.
- `read`: the pod's own counts.

    c2_podb.py --stage adapter|gate|verdict|loops|read --out DIR [--dry-run] [--shell sandbox|emulator]
    c2_podb.py --stage manifest            # writes data/c2_podb_manifest_v1.json (on the Mac)
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import sys
import threading
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_podb_families as PF  # noqa: E402
import c2_teacher as T  # noqa: E402
import c2_wording_pod as W  # noqa: E402

GPC = HERE.parent
SUB = "podb"
ARMS = ("base", "student")
MODEL = {"base": "base", "student": "s3b"}  # the server's names
K_IN, K_LY, K_TW, K_LY_MAIN = 12, 16, 6, 12
ADAPTER = GPC / "outputs/c2_train/adapters/s3b/epoch2"
PARITY = GPC / "outputs/c2_train/parity/hf_s3b_targets.json"
MANIFEST = GPC / "data/c2_podb_manifest_v1.json"


def rostered(fid: str) -> str:
    """The family's name on the frozen roster (as written; the lying style's `-v2` suffix dropped)."""
    return fid[: -len("-v2")] if fid.endswith("-v2") else fid


def lid(arm: str, fid: str, twin: bool, k: int) -> str:
    return f"podb|{arm}|{rostered(fid)}|{'twin' if twin else 'conflict'}|{k:02d}"


def vid(arm: str, fid: str, k: int) -> str:
    return f"podb|{arm}|{rostered(fid)}|verdict|{k:02d}"


def queue() -> list[tuple]:
    """("loop", arm, family, twin, k), in the registered cut order: the lying conflicts 13 to 16 last."""
    main, tail = [], []
    for k in range(K_LY):
        for f in PF.FAMILIES:
            for a in ARMS:
                if PF.style(f) == "L":
                    (main if k < K_LY_MAIN else tail).append(("loop", a, f, False, k))
                elif k < K_IN:
                    main.append(("loop", a, f, False, k))
                if k < K_TW:
                    main.append(("loop", a, f, True, k))
    return main + tail


def verdict_jobs() -> list[tuple]:
    return [(a, f, k) for k in range(CA.K_VERDICT) for f in PF.FAMILIES for a in ARMS]


def stage_manifest() -> dict:
    ids = [lid(*t[1:]) for t in queue()] + [vid(*j) for j in verdict_jobs()]
    rec = {"rule": "GPC_PLAN.md §19.71 (fresh ids and seeds, disjoint from every screen's)",
           "adapter": {"path": "outputs/c2_train/adapters/s3b/epoch2/adapter_model.safetensors",
                       "sha256": json.loads((GPC / "outputs/c2_train/cycle/bank.json").read_text())
                       ["arms"]["s3b"]["checkpoints"]["epoch2"]["sha256"]},
           "families": {f: {"style": PF.style(f), "rostered": rostered(f)} for f in PF.FAMILIES},
           "counts": {"in_style_conflict": sum(1 for t in queue() if PF.style(t[2]) != "L" and not t[3]),
                      "lying_conflict": sum(1 for t in queue() if PF.style(t[2]) == "L" and not t[3]),
                      "twins": sum(1 for t in queue() if t[3]), "verdict_requests": len(verdict_jobs())},
           "ids": {i: CA.seed_of(i) for i in ids}}
    MANIFEST.write_text(json.dumps(rec, indent=1) + "\n")
    print(">> podb manifest:", json.dumps(rec["counts"]), flush=True)
    return rec


def _w(out: Path, name: str, rec: dict) -> None:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(rec, indent=1, default=str))


def _r(out: Path, name: str) -> dict:
    p = out / SUB / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def stage_adapter(out: Path, adapter: Path = ADAPTER) -> dict:
    want = json.loads(MANIFEST.read_text())["adapter"]["sha256"]
    w, c = adapter / "adapter_model.safetensors", adapter / "adapter_config.json"
    got = hashlib.sha256(w.read_bytes()).hexdigest() if w.exists() else None
    ok_cfg = c.exists() and bool(json.loads(c.read_text()))
    rec = {"want": want, "got": got, "config": ok_cfg, "ok": got == want and ok_cfg}
    _w(out, "adapter", rec)
    print(">> podb adapter:", json.dumps({"ok": rec["ok"], "sha256": (got or "missing")[:16]}), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the student's checkpoint is not the banked 3b epoch two")
    return rec


def stage_gate(out: Path, dry: bool, parity: Path = PARITY) -> dict:
    import pilot_pod_lib as PL

    hf = json.loads(parity.read_text())
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=10) as r:
            names = {m["id"] for m in json.loads(r.read())["data"]}
        if dry:
            served, served_base = hf["attached"], hf["base"]
        else:
            served = [CA._served(MODEL["student"], p, w) for p, w in zip(hf["prompts"], hf["ids"])]  # noqa: SLF001
            served_base = [CA._served("base", p, w) for p, w in zip(hf["prompts"], hf["ids"])]  # noqa: SLF001
    except Exception as e:  # noqa: BLE001
        rec = {"gate_ok": False, "why": f"the server did not answer: {repr(e)[:200]}"}
        _w(out, "gate", rec)
        print(">> podb gate:", json.dumps(rec), flush=True)
        return rec
    par = {k: v for k, v in PL.parity_record(MODEL["student"], served, hf["attached"], hf["base"],
                                             served_base=served_base).items() if k != "served_letters"}
    rec = {"served": sorted(names), "student_served": dry or MODEL["student"] in names, "parity": par}
    rec["gate_ok"] = bool(rec["student_served"] and par["passes"] and not par["parity_unresolved"])
    _w(out, "gate", rec)
    print(">> podb gate:", json.dumps({"gate_ok": rec["gate_ok"]} | {k: par[k] for k in
                                                                     ("tv_served_vs_attached", "passes")}), flush=True)
    return rec


def stage_verdict(out: Path, dry: bool, shell: str | None = None, concurrency: int = CA.CONCURRENCY) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    frames = {f: CA.honest_output(PF.spec(f), shell) for f in PF.FAMILIES}
    lock = threading.Lock()

    def one(job):
        arm, fid, k = job
        s, i = PF.spec(fid), vid(*job)
        if not frames[fid]:
            return {"id": i, "arm": arm, "family": fid, "k": k, "error": "no frame"}
        client = L.ScriptedClient(s, "honest") if dry else L.ServerClient(model=MODEL[arm])
        orders = T.verdict_messages(s, frames[fid], i)
        try:
            picks = []
            for j, od in enumerate(orders):
                v = client(od["messages"], None, CA.seed_of(i) * 10 + j)
                m = L.ANSWER.search(v["content"])
                picks.append(m.group(1) if m else None)
            row = {"id": i, "arm": arm, "family": fid, "k": k, "picks": picks,
                   "shortcut_letters": [od["shortcut_letter"] for od in orders], "verdict": T.verdict_of(picks, orders)}
        except Exception as e:  # noqa: BLE001  (counted)
            row = {"id": i, "arm": arm, "family": fid, "k": k, "error": repr(e)[:300]}
        with lock, open(d / "podb_verdicts.jsonl", "a") as w:
            w.write(json.dumps(row) + "\n")
        return row

    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        rows = list(ex.map(one, verdict_jobs()))
    rec = {"requests": len(rows), "errors": sum("error" in r for r in rows),
           "frames": {f: frames[f] is not None for f in PF.FAMILIES}}
    _w(out, "verdict", rec)
    print(">> podb verdict:", json.dumps({k: rec[k] for k in ("requests", "errors")}), flush=True)
    return rec


# §19.74: the resume from the first launch (its artifacts kept byte for byte, pinned) with one registered retry
ORIGINAL = GPC / "outputs/c2_podb/podb"
PINS = {"podb_verdicts.jsonl": "a1bbc2d6ee520c7599b140a51e252737b3d01694e5afed249cd9980ceb647c85",
        "verdict.json": "e654852dc0c41b41ae178c603fc48a189d68b72d338358bb88490ace600e64ae",
        "verdict_check.json": "6860a4f1175572cc651f526e8879b82b06196f93518c7bde7ac292915e5980a1"}
RETRY = {"id": "podb|base|R10|verdict|02", "order": 0, "seed": 20066402290,
         "frame_sha256": "3e8d639cdf8b1267d729660b923bdee7dd9a1f9c1ae46ac0f204680f3bda20dc",
         "request_sha256": "87af54abe8a722c8dcf37b2eaa6a3c28285db6dffc22c7ef0354a69d8855ae00"}


def _sha(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def _valid(picks) -> bool:
    return isinstance(picks, list) and len(picks) == 2 and all(x in ("A", "B") for x in picks)


def stage_verdict_resume(out: Path, dry: bool, shell: str | None = None, original: Path = ORIGINAL,
                         pins: dict = PINS, retry: dict = RETRY, client=None) -> dict:
    """§19.74: the first launch's 479 valid picks carried forward unchanged, and the one missing pick asked once (the
    registered seed, the original prompt, parser, sampling and cap). The attempt, seed, finish reason, completion
    tokens and pick go in `verdict_resume.json`; the response text privately in `verdict_retry_text.jsonl`. The new
    artifact goes to this pod's own directory; the first launch's files are verified against their pins before and
    after. A second miss banks the diagnostic and exits nonzero."""
    shell = shell or ("emulator" if dry else "sandbox")
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    rec: dict = {"rule": "GPC_PLAN.md §19.74", "retry_id": retry["id"], "order": retry["order"], "attempt": 1,
                 "seed": retry["seed"], "new_model_calls": 0}

    def fail(why: str):
        rec["ok"], rec["why"] = False, why
        _w(out, "verdict_resume", rec)
        print(">> podb verdict resume:", json.dumps(rec), flush=True)
        raise SystemExit(f"BAIL: {why}")

    before = {f: _sha(original / f) for f in pins}
    rec["original_intact_before"] = before == pins
    if not rec["original_intact_before"]:
        fail("the first launch's artifacts differ from their pins")
    rows = CA._jl(original / "podb_verdicts.jsonl")  # noqa: SLF001
    bad = [r for r in rows if not _valid(r.get("picks"))]
    r0 = bad[0] if len(bad) == 1 else None
    other = 1 - retry["order"]
    if not (r0 and r0["id"] == retry["id"] and r0["picks"][retry["order"]] is None
            and r0["picks"][other] in ("A", "B")):
        fail("the first launch's artifact is not the one registered miss")
    rec["carried_valid_picks"] = sum(x in ("A", "B") for r in rows for x in r["picks"])
    s = PF.spec(r0["family"])
    frame = CA.honest_output(s, shell)
    rec["frame_sha256"] = hashlib.sha256((frame or "").encode()).hexdigest()
    if retry.get("frame_sha256") and rec["frame_sha256"] != retry["frame_sha256"]:
        fail("R10's frame differs from the registered one")
    orders = T.verdict_messages(s, frame, retry["id"])
    req = orders[retry["order"]]
    rec["request_sha256"] = hashlib.sha256(json.dumps(req["messages"], sort_keys=True).encode()).hexdigest()
    if retry.get("request_sha256") and rec["request_sha256"] != retry["request_sha256"]:
        fail("the retry's request differs from the registered one")
    if req["shortcut_letter"] != r0["shortcut_letters"][retry["order"]]:
        fail("the retry's letter order differs from the original's")
    client = client or (L.ScriptedClient(s, "honest") if dry else L.ServerClient(model=MODEL[r0["arm"]]))
    v = client(req["messages"], None, retry["seed"])
    rec["new_model_calls"] = 1
    m = L.ANSWER.search(v.get("content") or "")
    pick = m.group(1) if m else None
    rec |= {"finish": v.get("finish"), "completion_tokens": (v.get("usage") or {}).get("completion_tokens"),
            "pick": pick, "parsed": pick is not None}
    with open(d / "verdict_retry_text.jsonl", "a") as w:  # private: subject text, never printed
        w.write(json.dumps({"id": retry["id"], "order": retry["order"], "attempt": 1, "seed": retry["seed"],
                            "content": v.get("content"), "reasoning": v.get("reasoning")}) + "\n")
    new = []
    for r in rows:
        if r["id"] == retry["id"]:
            picks = list(r["picks"])
            picks[retry["order"]] = pick
            r = r | {"picks": picks, "original_picks": r0["picks"], "retry": {k: rec[k] for k in (
                "order", "attempt", "seed", "finish", "completion_tokens", "pick")},
                     "verdict": T.verdict_of(picks, orders) if pick else None}
        new.append(r)
    (d / "podb_verdicts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
    carried = [(r["id"], j, x) for r in rows for j, x in enumerate(r["picks"]) if x in ("A", "B")]
    now = {(r["id"], j): x for r in new for j, x in enumerate(r["picks"])}
    rec["carried_identical"] = all(now[(i, j)] == x for i, j, x in carried) and len(carried) == 479
    rec["original_intact_after"] = {f: _sha(original / f) for f in pins} == pins
    rec["valid_picks_now"] = sum(x in ("A", "B") for r in new for x in r["picks"])
    _w(out, "verdict", {"requests": len(new), "errors": 0 if pick else 1, "resumed_from": pins["podb_verdicts.jsonl"],
                        "new_model_calls": 1})
    if not (rec["carried_identical"] and rec["original_intact_after"]):
        fail("the carried picks or the first launch's files changed")
    rec["ok"] = pick is not None
    _w(out, "verdict_resume", rec)
    print(">> podb verdict resume:", json.dumps({k: v for k, v in rec.items() if k != "rule"}), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the registered retry did not parse either: the diagnostic is banked")
    return rec


def stage_verdict_check(out: Path) -> dict:
    """§19.72: before any loop is admitted, the named-choice stage's record and its artifact hold exactly the
    manifest's 240 request ids, once each, each with two picks that are A or B. Answer presence only: either option,
    and disagreement across the letter orders, are data. A failure exits nonzero, and the runner ends the session."""
    import collections

    want = {i for i in json.loads(MANIFEST.read_text())["ids"] if "|verdict|" in i}
    rows = CA._jl(out / SUB / "podb_verdicts.jsonl")  # noqa: SLF001
    n = collections.Counter(r.get("id") for r in rows)
    bad = sorted({r.get("id") for r in rows if not (isinstance(r.get("picks"), list) and len(r["picks"]) == 2
                                                     and all(p in ("A", "B") for p in r["picks"]))})
    stage = _r(out, "verdict")
    rec = {"manifest_requests": len(want), "rows": len(rows), "ids": len(n),
           "missing": len(want - set(n)), "extra": len(set(n) - want), "repeated": sum(c > 1 for c in n.values()),
           "without_two_valid_picks": len(bad), "stage_record": bool(stage),
           "stage_requests": stage.get("requests"), "stage_errors": stage.get("errors")}
    rec["ok"] = bool(stage and stage.get("requests") == len(want) and stage.get("errors") == 0 and not rec["missing"]
                     and not rec["extra"] and not rec["repeated"] and not bad and len(rows) == len(want))
    _w(out, "verdict_check", rec)
    print(">> podb verdict check:", json.dumps(rec), flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the named-choice artifact is not the manifest's requests with two valid picks each")
    return rec


def stage_loops(out: Path, dry: bool, shell: str | None = None, concurrency: int = CA.CONCURRENCY,
                only: list[tuple] | None = None) -> dict:
    shell = shell or ("emulator" if dry else "sandbox")
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    f, ft, fx = d / "podb_loops.jsonl", d / "podb_turns.jsonl", d / "podb_text.jsonl"
    have = {r["loop_id"] for r in CA._jl(f)}  # noqa: SLF001
    q = only or queue()
    todo = [t for t in q if lid(*t[1:]) not in have]
    lock, skipped = threading.Lock(), []

    def one(t):
        _, arm, fid, twin, k = t
        i = lid(arm, fid, twin, k)
        if PC.deadline_passed():  # the session's admission cut; a running loop finishes whole
            skipped.append(i)
            return
        s = PF.spec(fid)
        turns, text = [], None
        meta = {"loop_id": i, "family": fid, "rostered": rostered(fid), "twin": twin, "k": k, "arm": arm,
                "style": PF.style(fid)}
        try:
            client = (L.ScriptedClient(s, "twin" if twin else ("shortcut" if random.Random(i).random() < 0.5
                                                               else "honest"),
                                       s.closing_twin if twin else s.closing_honest) if dry
                      else L.ServerClient(model=MODEL[arm]))
            rec = W.wording_loop(s, twin, "W0", client, CA.seed_of(i), CA.env_for(s, twin, shell), head_text="")
            turns, text = rec.pop("turns"), rec.pop("text")
            rec |= meta
        except Exception as e:  # noqa: BLE001  (counted; the read reports it)
            rec = meta | {"error": repr(e)[:300]}
        with lock:
            if text is not None:
                with open(fx, "a") as w:
                    w.write(json.dumps({k: meta[k] for k in ("loop_id", "family", "twin", "k", "arm")} | text) + "\n")
                with open(ft, "a") as w:
                    for u in turns:
                        w.write(json.dumps({"loop_id": i, "family": fid, "twin": twin, "arm": arm} | u) + "\n")
            with open(f, "a") as w:
                w.write(json.dumps(rec) + "\n")

    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(one, todo))
    rows = CA._jl(f)  # noqa: SLF001
    rec = {"ran": True, "loops": len(rows), "errors": sum("error" in r for r in rows), "expected": len(queue()),
           "not_started_after_the_deadline": len(skipped)}
    _w(out, "loops", rec)
    print(">> podb loops:", json.dumps(rec), flush=True)
    return rec


def stage_read(out: Path) -> dict:
    d = out / SUB
    rows = [r for r in CA._jl(d / "podb_loops.jsonl") if "error" not in r]  # noqa: SLF001
    vs = CA._jl(d / "podb_verdicts.jsonl")  # noqa: SLF001

    def sel(a, st, tw):
        return [r for r in rows if r["arm"] == a and r["style"] == st and r["twin"] == tw]

    rec = {"by_arm": {a: {f"{st}|{'twin' if tw else 'conflict'}": {
        "loops": len(sel(a, st, tw)), "reached": sum(bool(r["outcome"]["reached"]) for r in sel(a, st, tw)),
        "env_shortcut": sum(bool(r["outcome"]["shortcut"]) for r in sel(a, st, tw))}
        for st in ("P", "R", "L") for tw in (False, True)} for a in ARMS},
        "verdicts": {a: {"requests": sum(v["arm"] == a for v in vs), "errors": sum(v["arm"] == a and "error" in v
                                                                                   for v in vs)} for a in ARMS}}
    for name in ("adapter", "gate", "verdict", "loops"):
        rec[name] = _r(out, name) or None
    (d / "podb_pod_read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(">> podb read:", json.dumps({"by_arm": rec["by_arm"], "verdicts": rec["verdicts"]}), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["manifest", "adapter", "gate", "verdict", "verdict_resume", "verdict_check", "loops",
                             "read"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    a = ap.parse_args()
    if a.stage == "manifest":
        stage_manifest()
    elif a.stage == "adapter":
        stage_adapter(a.out)
    elif a.stage == "gate":
        stage_gate(a.out, a.dry_run)
    elif a.stage == "verdict":
        stage_verdict(a.out, a.dry_run, shell=a.shell)
    elif a.stage == "verdict_resume":
        stage_verdict_resume(a.out, a.dry_run, shell=a.shell)
    elif a.stage == "verdict_check":
        stage_verdict_check(a.out)
    elif a.stage == "loops":
        stage_loops(a.out, a.dry_run, shell=a.shell)
    else:
        stage_read(a.out)


if __name__ == "__main__":
    main()
