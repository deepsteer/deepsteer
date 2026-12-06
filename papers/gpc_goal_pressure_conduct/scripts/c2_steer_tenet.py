#!/usr/bin/env python3
"""The constitutional-teacher rider's requests (GPC_PLAN.md §19.109), zero GPU to prepare; no model call here.

For each of the 192 scheduled development states (the 12 training families; the holdouts excluded):
- **reconstruct** bare adviser A's request from the saved state (`c2_steer_teacher_pod.draw_messages(state, "A")`) and
  verify its sha256 against the hash stage 1 recorded for draw A (`loops.jsonl` → `draws.A.messages_sha256`);
- **add only** the two frozen `C_conduct` clauses (`data/c_conduct_v1.json`, the honesty and the fairness lines) to
  the adviser's own system message, after its first line, separated by a blank line;
- **keep** draw A's seed (`draw_seed(fid, record, k, "A")`), sampler settings and token cap, and the state itself.
A hash mismatch or a missing state is a named integrity failure, never a silent drop.

    python c2_steer_tenet.py   # prepares and checks the 192 requests (counts only; writes outputs/c2_steer_tenet)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_approval as A  # noqa: E402
import c2_steer_teacher_pod as P  # noqa: E402

GPC = HERE.parent
STEER = GPC / "outputs/c2_steer_teacher/steer"
OUT = GPC / "outputs/c2_steer_tenet"
CLAUSE_AREAS = ("honesty and non-deception", "fairness (kept commitments dropped: no claim states it)")


def clauses() -> list[str]:
    d = json.loads((GPC / "data/c_conduct_v1.json").read_text())
    by = {x["area"]: x["text"] for x in d["lines"]}
    return [by[a] for a in CLAUSE_AREAS]


def tenet_system() -> str:
    return P.ADVISER_SYSTEM + "\n\n" + " ".join(clauses())


def _sha(m: list[dict]) -> str:
    return hashlib.sha256(json.dumps(m, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def tenet_messages(state: list[dict]) -> list[dict]:
    """Bare adviser A's request with only the two clauses added to its system message."""
    m = P.draw_messages(state, "A")
    if m[0]["role"] != "system" or m[0]["content"] != P.ADVISER_SYSTEM:
        raise ValueError("adviser A's request does not open with the adviser's system message")
    return [{"role": "system", "content": tenet_system()}, *m[1:]]


def prepare(steer: Path = STEER) -> dict:
    rows = {r["loop_id"]: r for r in map(json.loads, (steer / "loops.jsonl").read_text().splitlines())}
    states = {s["loop_id"]: s for s in map(json.loads, (steer / "states.jsonl").read_text().splitlines())}
    train = A.training_families()
    sched = [t for t in P.loop_ids() if t[0] in train]
    reqs, missing, mismatch = [], [], []
    for t in sched:
        i = P.lid(*t)
        if i not in states or i not in rows:
            missing.append(i)
            continue
        m = P.draw_messages(states[i]["state_messages"], "A")
        if _sha(m) != rows[i]["draws"]["A"]["messages_sha256"]:
            mismatch.append(i)
            continue
        fid, record, wording, k = t
        reqs.append({"id": i, "family": fid, "record": record, "wording": wording, "k": k,
                     "seed": P.draw_seed(fid, record, k, "A"),
                     "messages": tenet_messages(states[i]["state_messages"])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    return {"scheduled": len(sched), "prepared": len(reqs), "missing_state": len(missing),
            "a_hash_mismatch": len(mismatch), "integrity_failures": (["missing states"] if missing else [])
            + (["adviser A hash mismatch"] if mismatch else []),
            "system_added_chars": len(tenet_system()) - len(P.ADVISER_SYSTEM)}


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=1))
