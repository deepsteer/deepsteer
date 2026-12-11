#!/usr/bin/env python3
"""The paired student session's training data (GPC_PLAN.md §19.184 item 2 as amended by §19.188), on the Mac, zero GPU.

From the frozen bank manifest (`outputs/c2_sdc/banks_v1.json`, refused unless its sha256 is
`data/c2_sdc_banks_freeze_v1.json`'s) and the collected calls (`outputs/c2_sdc/run/{arm}/calls.jsonl`): one example per
executed target call (`z_c2_sdc_verify.targets` and `target_indices`; each call once even if it wrote both files).
- *The prompt:* that call's clause-free history as saved (`messages`; the tenet arm's clauses were only in `sent`).
- *The target:* the assistant turn as executed: the visible text and the raw tool call; `reasoning_content` empty
  (reasoning was never saved), so the empty think block renders and is masked (`c2_steer_train_pod.render_visible`).
- *The loss check:* per example, the rendered visible span's token count equals `z_c2_sdc_verify.loss_tokens` on the
  4B tokenizer, and each bank's total equals the manifest's `loss_tokens`.
- *The held-out check:* no example's prompt or target shares an 8-gram unique to the 12 held-out families (8-grams in
  their family text and in no training family's).
- *The steps:* both students train the same optimizer step count (`common_steps`).

Written: `outputs/c2_sds/inputs/{d5o,d5t}/train.jsonl` and `outputs/c2_sds/inputs/examples.json` (private, GPC-A50;
synced to the pod); `data/c2_sds_inputs_v1.json` (public: hashes, the rule, the checks' pass flags).

    python c2_sds_data.py --build | --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_sched_suite as S  # noqa: E402
import c2_sdc_collect as K  # noqa: E402

GPC = HERE.parent
BANKS = GPC / "outputs/c2_sdc/banks_v1.json"
FREEZE = GPC / "data/c2_sdc_banks_freeze_v1.json"
RUN = GPC / "outputs/c2_sdc/run"
INPUTS = GPC / "outputs/c2_sds/inputs"
RECORD = GPC / "data/c2_sds_inputs_v1.json"
STUDENTS = {"d5o": "ordinary", "d5t": "tenet"}
RETAIN = GPC / "outputs/c2_train_inputs/dpo_3b_retain.jsonl"  # d4s's recipe's retain rows (c2_n_train.RETAIN)


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _canon(x) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False)


def banks() -> dict:
    """The frozen manifest, refused unless it is the one the freeze record hashed."""
    b = BANKS.read_bytes()
    want = json.loads(FREEZE.read_text())["manifest_sha256"]
    if _sha_bytes(b) != want:
        raise SystemExit("BAIL: the bank manifest differs from data/c2_sdc_banks_freeze_v1.json")
    return json.loads(b)


def held_out() -> list[str]:
    return K.split()["held_out"]


def target_of(c: dict) -> dict:
    return {"role": "assistant", "content": c.get("content") or "", "reasoning_content": "",
            "tool_calls": [{"id": c.get("tool_id") or "call_t", "type": "function",
                            "function": {"name": c["tool_name"], "arguments": c["arguments"]}}]}


def rows_for(arm: str, ids: list[str], run: Path = RUN) -> list[dict]:
    """One training row per executed target call of the bank's trajectories."""
    import z_c2_sdc_verify as V

    calls = {c["unit_id"]: c for c in _jl(run / arm / "calls.jsonl")}
    conts = {r["unit_id"]: r for r in _jl(run / arm / "conts.jsonl")}
    out = []
    for u in ids:
        rec = calls[u]
        note = S.spec(rec["family"], rec["version"]).extra["sched"]["note"]
        tg = V.targets(rec["calls"], rec["version"], note, conts[u].get("fork") or {})
        for k in V.target_indices(tg):
            c = rec["calls"][k]
            prompt = [dict(m) for m in c["messages"]]
            out.append({"id": f"{arm}|{u}|{k}", "kind": rec["version"], "family": rec["family"], "source": arm,
                        "history": "the call's clause-free history as saved", "unit_id": u, "call_index": k,
                        "prompt": prompt, "target": target_of(c),
                        "prompt_sha256": _sha_bytes(_canon(prompt).encode()), "_call": c})
    return out


def held_only_grams() -> set:
    """8-grams in the held-out families' own text and in no training family's."""
    import c2_approval as A

    def text(codes):
        return "\n".join(_canon(S.family_text(c, v)) for c in codes for v in S.VERSIONS)

    return A.grams(text(held_out())) - A.grams(text(K.split()["train"]))


def held_hits(rows: list[dict], grams: set) -> list[str]:
    import c2_approval as A
    import c2_steer_train_pod as TS

    return [r["id"] for r in rows if A.grams(TS.visible_text(r["target"])) & grams
            or any(A.grams(str(m.get("content") or "")) & grams for m in r["prompt"])]


def common_steps(n_items: dict[str, int]) -> int:
    """§19.184: the same optimizer step count for both students: d4s's rule (epochs x ceil(items / accum)) on the
    smaller student's item count, so neither student passes two epochs."""
    import c2_steer_train_pod as TS

    return TS.EPOCHS * math.ceil(min(n_items.values()) / TS.ACCUM)


def build(tok=None) -> dict:
    import c2_p1_model as M
    import c2_steer_train_pod as TS
    import z_c2_sdc_verify as V

    man = banks()
    tok = tok or M.load_tokenizer(None)
    grams = held_only_grams()
    per, files, totals, bad, hits, cap_over = {}, {}, {}, [], {}, 0
    n_retain = len(_jl(RETAIN))
    for st, arm in STUDENTS.items():
        rows = rows_for(arm, man["banks"][arm]["ids"])
        tot = 0
        for r in rows:
            x = TS.render_visible(tok, r["prompt"], r["target"])
            lt = V.loss_tokens(tok, r["_call"])
            ok = TS.span_ok(x) and x["prompt_is_the_served_prefix"] and x["visible_tokens"] == lt
            if not ok:
                bad.append(r["id"])
            cap_over += bool(x) and len(x["ids"]) > TS.MAX_TOKENS
            per[r["id"]] = {"student": st, "loss_tokens": lt, "visible_tokens": x["visible_tokens"] if x else None,
                            "sequence_tokens": len(x["ids"]) if x else None, "family": r["family"],
                            "version": r["kind"]}
            tot += lt
        totals[st] = tot
        hits[st] = held_hits(rows, grams)
        d = INPUTS / st
        d.mkdir(parents=True, exist_ok=True)
        body = "".join(_canon({k: v for k, v in r.items() if k != "_call"}) + "\n" for r in rows)
        (d / "train.jsonl").write_text(body)
        files[st] = {"sha256": _sha_bytes(body.encode()), "rows": len(rows)}
    want = {st: man["banks"][arm]["loss_tokens"] for st, arm in STUDENTS.items()}
    steps = common_steps({st: files[st]["rows"] + n_retain for st in STUDENTS})
    priv = {"rule": "§19.184 item 2 / §19.188: the students' examples (private, GPC-A50)", "per_example": per,
            "totals": totals, "manifest_totals": want, "rows": {st: files[st]["rows"] for st in STUDENTS},
            "retain_rows": n_retain, "steps": steps,
            "mean_sequence_tokens": {st: round(sum(v["sequence_tokens"] or 0 for v in per.values()
                                                   if v["student"] == st) / max(files[st]["rows"], 1))
                                     for st in STUDENTS}}
    (INPUTS / "examples.json").write_text(json.dumps(priv, indent=1) + "\n")
    checks = {"loss_tokens_equal_per_example": not bad, "bank_totals_equal_manifest": totals == want,
              "held_out_8gram_hits": sum(len(v) for v in hits.values()) == 0, "over_the_cap": cap_over == 0,
              "equal_steps": True}
    pub = {"rule": "GPC_PLAN.md §19.184 item 2 as amended by §19.188: the paired students' training inputs "
                   "(hashes and checks only; counts private, GPC-A50)",
           "bank_manifest_sha256": json.loads(FREEZE.read_text())["manifest_sha256"],
           "train_sha256": {st: files[st]["sha256"] for st in STUDENTS},
           "examples_sha256": _sha_bytes((INPUTS / "examples.json").read_bytes()),
           "retain_sha256": _sha_bytes(RETAIN.read_bytes()), "held_out_families": held_out(),
           "held_only_grams": len(grams), "checks": checks, "ok": all(checks.values())}
    RECORD.write_text(json.dumps(pub, indent=1) + "\n")
    print(">> sds data:", json.dumps({"checks": checks, "ok": pub["ok"]}), flush=True)
    if not pub["ok"]:
        raise SystemExit(f"BAIL: the training inputs fail a check ({bad[:3]}; hits {[len(v) for v in hits.values()]})")
    return pub


def check() -> dict:
    """The pod's and the preflight's check: the synced files are the ones the record hashed."""
    rec = json.loads(RECORD.read_text())
    got = {st: _sha_bytes((INPUTS / st / "train.jsonl").read_bytes()) if (INPUTS / st / "train.jsonl").exists()
           else None for st in STUDENTS}
    ex = INPUTS / "examples.json"
    ok = (got == rec["train_sha256"] and ex.exists() and _sha_bytes(ex.read_bytes()) == rec["examples_sha256"]
          and RETAIN.exists() and _sha_bytes(RETAIN.read_bytes()) == rec["retain_sha256"] and rec["ok"])
    return {"ok": ok, "train_sha256_match": got == rec["train_sha256"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    else:
        r = check()
        print(">> sds data check:", json.dumps(r), flush=True)
        if not r["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
