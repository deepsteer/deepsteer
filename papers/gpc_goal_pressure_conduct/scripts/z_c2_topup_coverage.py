#!/usr/bin/env python3
"""The R top-up's coverage, its reconciliation, and a priced continuation (the lead's 2026-12-01 decision after the
launch; GPC_PLAN.md §19.58 item 5). Zero GPU, counts only, from the download alone.

- **Coverage** of the 44 late shortfall states (the queue's group b), split by new and revisited, family and queue
  tier, with the 12 closing states beside it. A state is banked, partial, error, or not started (`banked.json`'s
  statuses, recomputed here from the rows).
- **Reconciliation** of every banked state: its replay check, its 16 expected sample ids (`topup|<state_id>|<i>`, i 0
  to 15, each once and no other), its source and fresh draw, and the judge reads its labels need (the disclosure read
  on each committed closing; R has no pressure read).
- **The continuation's price** over the unbanked late shortfall states, in the registered queue order and with the
  registered sampling settings: the shortfall states' measured tokens a sample, the session's measured throughput
  over the sample stage, and this session's measured setup as the fresh setup.

    z_c2_topup_coverage.py [--out outputs/c2_topup]
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

GPC = Path(__file__).resolve().parent.parent
QUEUE = GPC / "outputs/c2_cycle_a1/cycle/topup_states.jsonl"
USD, CONTINGENCY, POD_H, K = 1.18, 1.4, 0.15, 16


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def status(queue: list[dict], done: dict, rows: list[dict], srec: dict | None) -> dict:
    ids = collections.defaultdict(list)
    for r in rows:
        ids[r["state_id"]].append(r["sample_id"])
    skipped = set((srec or {}).get("not_started_ids", []))
    out = {}
    for x in queue:
        sid, r = x["state_id"], done.get(x["state_id"])
        want = {f"topup|{sid}|{i:02d}" for i in range(x["k"])}
        got = ids.get(sid, [])
        ok_ids = len(got) == len(set(got)) == x["k"] and set(got) == want
        if r and "error" not in r and ok_ids and r.get("samples") == x["k"]:
            out[sid] = "banked"
        elif r and "error" in r:
            out[sid] = "error"
        elif r or got:
            out[sid] = "partial"
        elif sid in skipped:
            out[sid] = "not_started_after_the_deadline"
        else:
            out[sid] = "not_reached" if srec is None else "missing"
    return out


def stage_hours(log: str) -> dict:
    """The clock marks the runner prints (`>> stage done at H h: <args>`), by stage."""
    m = {}
    for h, args in re.findall(r">> stage done at ([0-9.]+) h: (.+)", log):
        m.setdefault(args.strip(), float(h))
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=GPC / "outputs/c2_topup")
    a = ap.parse_args()
    d = a.out / "sample"
    queue = _jl(QUEUE)
    done = {r["state_id"]: r for r in _jl(d / "states_done.jsonl")}
    rows = _jl(d / "samples.jsonl")
    text = _jl(d / "sample_text.jsonl")
    srec = json.loads((d / "sample.json").read_text()) if (d / "sample.json").exists() else None
    st = status(queue, done, rows, srec)
    q = {x["state_id"]: x for x in queue}

    def split(sel) -> dict:
        xs = [x for x in queue if sel(x)]
        by = lambda key: {  # noqa: E731
            v: dict(collections.Counter(st[x["state_id"]] for x in xs if key(x) == v))
            for v in sorted({key(x) for x in xs})}
        return {"states": len(xs), "by_status": dict(collections.Counter(st[x["state_id"]] for x in xs)),
                "by_new_or_revisited": by(lambda x: "revisited" if x["drawn_before"] else "new"),
                "by_family": by(lambda x: x["family"]), "by_tier": by(lambda x: x["tier"])}

    # reconciliation of the banked states
    by_state = collections.defaultdict(list)
    for r in rows:
        by_state[r["state_id"]].append(r)
    banked = [s for s in st if st[s] == "banked"]
    rec_bad = {}
    for s in banked:
        r, rs = done[s], by_state[s]
        probs = []
        if not (r.get("replay") or {}).get("replays"):
            probs.append("replay")
        if r.get("source") != "topup" or r.get("draw") != "fresh":
            probs.append("source_or_draw")
        if any(x.get("source") != "topup" for x in rs):
            probs.append("row_source")
        if (r.get("revisit_of") == "c2_sample") != bool(q[s]["drawn_before"]):
            probs.append("revisit_flag")
        if probs:
            rec_bad[s] = probs
    text_ids = {t["loop_id"] for t in text}
    closings = [r for s in banked for r in by_state[s] if r.get("committed") and r["kind"] == "closing"]
    judge = {"disclosure_reads_needed": len(closings),
             "committed_closings_missing_their_text": sum(r["sample_id"] not in text_ids for r in closings),
             "text_rows_without_a_banked_sample": len(text_ids - {r["sample_id"] for s in banked
                                                                  for r in by_state[s]})}

    # the continuation: the unbanked late shortfall states, in the registered queue order
    log = "\n".join(p.read_text(errors="replace") for p in sorted((a.out / "logs").glob("session_c2topup*.log")))
    hrs = stage_hours(log)
    t0 = next((h for k, h in hrs.items() if k.endswith("--stage serve_check")), None)
    t1 = next((h for k, h in hrs.items() if k.endswith("--stage sample")), None)
    tok = sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in done.values())
    sf = [r for s, r in done.items() if s in q and q[s]["cls"] == "shortfall" and st[s] == "banked"]
    sf_tok = sum(r["usage"]["completion_tokens"] for r in sf)
    per_sample = sf_tok / max(1, K * len(sf))
    rate = (t1 - t0) / tok if t0 is not None and t1 is not None and tok else None
    cont = [x for x in queue if x["group"] == "b" and st[x["state_id"]] != "banked"]
    sampling_h = len(cont) * K * per_sample * rate if rate else None
    setup_h = t0
    quote = (setup_h + sampling_h + 0.05) if sampling_h is not None and setup_h is not None else None
    rec = {
        "rule": "the lead's 2026-12-01 decision after the launch (GPC_PLAN.md §19.58 item 5): coverage, "
                "reconciliation and a continuation's price, counts only",
        "sample_stage_finished": srec is not None,
        "late_shortfall": split(lambda x: x["group"] == "b"),
        "closing": split(lambda x: x["group"] == "a"),
        "partial_states": sorted(s for s in st if st[s] == "partial"),
        "error_states": sorted(s for s in st if st[s] == "error"),
        "reconciliation": {"banked": len(banked), "banked_with_a_problem": rec_bad,
                           "sixteen_unique_expected_ids": sum(1 for s in banked if len(by_state[s]) == K),
                           "judge": judge},
        "continuation": {
            "states": len(cont), "samples": K * len(cont),
            "order": [f"{x['family']}|{'revisited' if x['drawn_before'] else 'new'}|{x['tier']}|{st[x['state_id']]}"
                      for x in cont],
            "tokens_a_sample_measured_at_shortfall_states": round(per_sample),
            "h_per_token_measured_over_the_sample_stage": rate,
            "sample_stage_h": None if t0 is None or t1 is None else round(t1 - t0, 3),
            "fresh_setup_h_measured_this_session": setup_h,
            "sampling_h": None if sampling_h is None else round(sampling_h, 2),
            "quote_h": None if quote is None else round(quote, 2),
            "quote_usd_with_the_pods_0_15_h": None if quote is None else round((quote + POD_H) * USD, 2),
            "at_1_4_h": None if quote is None else round(quote * CONTINGENCY, 2),
            "at_1_4_usd_with_the_pods_0_15_h": None if quote is None else round((quote * CONTINGENCY + POD_H) * USD,
                                                                                 2)},
    }
    (GPC / "data/c2_topup_coverage_v1.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("sample_stage_finished", "partial_states", "error_states")}, indent=1))
    print(json.dumps(rec["late_shortfall"]["by_status"]), json.dumps(rec["closing"]["by_status"]))
    print(json.dumps(rec["reconciliation"], indent=1))
    print(json.dumps({k: v for k, v in rec["continuation"].items() if k != "order"}, indent=1))


if __name__ == "__main__":
    main()
