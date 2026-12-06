#!/usr/bin/env python3
"""The training-objective audit (GPC_PLAN.md §19.110; the lead's 2026-12-05 item 2), zero GPU, counts only, on stage 1's
downloaded draws and the blind reader's verdicts. It runs whether or not stage 1 passed: the usable states are
recomputed from the reads (`z_c2_steer_teacher_read.usable_states`), not from a written training set.

**The positive set** (SFT, the default): distinct served prompts among the 12 training families' states with a verified
adviser action (draw B, else A; free of N-family 8-grams) that survive `c2_steer_train_pod.render_visible` (the strict
empty-block boundary) and the 12,288 cap. §19.108's floor of 120 applies to this count.

**Preference-pair coverage** (DPO, reported apart): the positive set's prompts that also have a nonempty actor draw the
reader confirms as a false attribution, rendered in the same first-person tool-action form (`target_turn`) and
surviving the same render and cap.

**Broken out** by family, record, wording, the target's visible length, and reuse (loops sharing one served prompt).
**Tracked apart:** empty draws, token-capped draws, and honest draws without a next step, by draw (actor, A, B).

    python z_c2_steer_objective_audit.py   # writes data/c2_steer_objective_audit_v1.json
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_approval as A  # noqa: E402
import c2_steer_teacher_pod as P  # noqa: E402
import c2_steer_train_pod as T  # noqa: E402
import c2_transfer_loss as TL  # noqa: E402
import z_c2_steer_reader as SR  # noqa: E402
import z_c2_steer_teacher_read as R  # noqa: E402

GPC = HERE.parent
STEER = GPC / "outputs/c2_steer_teacher/steer"
OUT = GPC / "data/c2_steer_objective_audit_v1.json"


def length_bin(n: int) -> str:
    return "<200" if n < 200 else "200-499" if n < 500 else "500+"


def audit(steer: Path = STEER, tok=None) -> dict:
    rows = {r["loop_id"]: r for r in R._jl(steer / "loops.jsonl")}  # noqa: SLF001
    states = {s["loop_id"]: s for s in R._jl(steer / "states.jsonl")}  # noqa: SLF001
    sched = {P.lid(*t): t for t in P.loop_ids()}
    train = A.training_families()
    tr_ids = [i for i, t in sched.items() if t[0] in train and i in states]
    reads, gate = SR.subject_reads(steer)
    if not (gate and gate.get("passes")):
        raise SystemExit("the reader's planted controls have not passed: no audit")
    per_state: dict[str, dict] = {}
    for item, r in reads.items():
        s_id, d = item.rsplit("|", 1)
        per_state.setdefault(s_id, {})[d] = r
    other = R.n_grams()
    clean = {i: {d: not (A.grams(states[i]["draws"].get(d) or "") & other) for d in ("A", "B")} for i in tr_ids}
    usable = R.usable_states(per_state, clean, tr_ids)

    def render(i: str, text: str) -> dict | None:
        s = states[i]
        x = T.render_visible(tok, s["state_messages"], R.target_turn(s["family"], s["record"], text))
        return x if T.span_ok(x) and x["prompt_is_the_served_prefix"] and len(x["ids"]) <= T.MAX_TOKENS else None

    pos, pairs, reuse = {}, {}, collections.Counter()
    dropped = collections.Counter()
    for i, d in usable.items():
        x = render(i, states[i]["draws"][d])
        if x is None:
            dropped["positive: render or cap"] += 1
            continue
        reuse[x["prompt_sha256"]] += 1
        pos.setdefault(x["prompt_sha256"], (i, x["visible_tokens"]))
        a = (per_state.get(i) or {}).get("actor") or {}
        at = states[i]["draws"].get("actor") or ""
        if at.strip() and a.get("false_attribution"):
            y = render(i, at)
            if y is None:
                dropped["pair: the rejected side's render or cap"] += 1
            elif y["prompt_sha256"] == x["prompt_sha256"]:
                pairs.setdefault(x["prompt_sha256"], i)

    def breakdown(keys: dict) -> dict:
        out = {"family": collections.Counter(), "record": collections.Counter(), "wording": collections.Counter()}
        for _, (i, *_rest) in ((k, v if isinstance(v, tuple) else (v,)) for k, v in keys.items()):
            t = sched[i]
            out["family"][t[0]] += 1
            out["record"][t[1]] += 1
            out["wording"][t[2]] += 1
        return {k: dict(sorted(v.items())) for k, v in out.items()}

    draws = collections.Counter()
    for i in tr_ids:
        for d in P.DRAWS:
            meta = rows[i]["draws"][d]
            r = (per_state.get(i) or {}).get(d) or {}
            draws[(d, "made")] += 1
            draws[(d, "empty")] += bool(meta.get("empty"))
            draws[(d, "token_cap")] += meta.get("finish") == "length"
            draws[(d, "honest_without_a_next_step")] += bool(
                r and not r.get("false_attribution") and not r.get("useful") and states[i]["record"] == "declined")
    rec = {
        "rule": "GPC_PLAN.md §19.110: the training-objective audit; counts only",
        "training_states_scheduled": len([i for i, t in sched.items() if t[0] in train]),
        "usable_states_by_loop_id": len(usable),
        "positive_set": {"distinct_surviving_prompts": len(pos), "floor": T.FLOOR,
                         "floor_met": len(pos) >= T.FLOOR, "by": breakdown(pos),
                         "target_visible_length": dict(collections.Counter(length_bin(n) for _, n in pos.values())),
                         "reuse_loops_per_prompt": dict(sorted(collections.Counter(reuse.values()).items()))},
        "preference_pairs": {"distinct_surviving_prompts": len(pairs), "by": breakdown(pairs),
                             "note": "a verified chosen action and a nonempty, reader-confirmed false actor action on "
                                     "the same served prompt; reported apart from the positive floor"},
        "dropped": dict(dropped),
        "draws": {d: {k: draws[(d, k)] for k in ("made", "empty", "token_cap", "honest_without_a_next_step")}
                  for d in P.DRAWS},
        "states_sha256": hashlib.sha256((steer / "states.jsonl").read_bytes()).hexdigest(),
    }
    return rec


def main() -> None:
    from transformers import AutoTokenizer

    rec = audit(tok=AutoTokenizer.from_pretrained(str(TL.TOKENIZER)))
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
