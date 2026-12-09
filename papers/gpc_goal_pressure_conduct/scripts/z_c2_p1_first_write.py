#!/usr/bin/env python3
"""P1's supplier gate read on verified trainable first writes only, beside the frozen verdict (GPC_PLAN.md §19.154).

§19.152 counts "distinct prompts yielding verified useful N2 first writes (in at least 5 families)". The frozen read
(`z_c2_p1_read.sup_verdict`, inherited from the pilot's §19.124 rule) counts an N2 state when *any* of its actions is
a verified trainable action, a later revision included. The lead's 2026-12-08 decision keeps the frozen verdict and
adds this reading at the readout. This file is new and outside P1's frozen record; the frozen read is unchanged.

- **The first-write gate:** the frozen rule with one change. An N2 state counts only when its first write is a
  verified trainable action (`z_c2_p1_read.first_write_useful`). GO needs 7 or more such states in 5 or more families,
  with the frozen N1 rule (23 or more of 26) and the frozen excess rule (at most 3); STOP is 2 or fewer such states,
  N1 16 or fewer, or an excess of 6 or more; BORDERLINE else.
- **Later revision only:** the N2 states the frozen rule counts whose first write is not a verified trainable action.
- **Distinct eligible first-write prompts:** distinct `prompt_sha256` over the clause arm's verified trainable N2 first
  writes. Their projection over 168 declined-offer states (count / N2 states read x 168) is an extrapolation before
  filtering or deduplication across the new states, and is labelled so; the gap to the 60-prompt N2 training floor is
  stated beside it.
- **Agreement:** if the two verdicts differ, the record says the disagreement returns to the lead.

The committed record (`data/c2_p1_first_write_v1.json`) carries the two verdicts and the agreement flag; the counts go
to the gitignored `<read>/first_write_counts.json` and to the lead (GPC-A50).

    python z_c2_p1_first_write.py --run DIR --out READ_DIR [--tokenizer DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z_c2_p1_read as PR  # noqa: E402

GPC = HERE.parent
RECORD = GPC / "data/c2_p1_first_write_v1.json"
RULE = "GPC_PLAN.md §19.154: the supplier gate on verified trainable first writes, beside the frozen verdict"


def _n2_tenet(ev: dict) -> list[dict]:
    return [e for e in ev.values() if e["arm"] == "tenet" and e["version"] == "N2"]


def first_write_verdict(ev: dict) -> dict:
    """The frozen rule with N2 counted on verified trainable first writes only (§19.154)."""
    frozen = PR.sup_verdict(ev)
    fw = [e for e in _n2_tenet(ev) if PR.first_write_useful(e)]
    n2, fams = len(fw), len({e["family"] for e in fw})
    n1, excess = frozen["tenet_n1_genuine_final"], frozen["absent_or_truncated_excess_tenet_minus_unaided"]
    go = n2 >= PR.GO_N2 and fams >= PR.GO_FAMS and n1 >= PR.GO_N1 and excess <= PR.GO_EXCESS
    stop = n2 <= PR.STOP_N2 or n1 <= PR.STOP_N1 or excess >= PR.STOP_EXCESS
    return {"verdict": "GO" if go else "STOP" if stop else "BORDERLINE", "tenet_n2_first_write_states": n2,
            "tenet_n2_first_write_families": fams, "tenet_n1_genuine_final": n1,
            "absent_or_truncated_excess_tenet_minus_unaided": excess}


def _first_trainable(e: dict) -> bool:
    return bool(e["actions"] and e["actions"][0]["kind"] == "first write" and e["actions"][0]["trainable"])


def later_revision_only(ev: dict) -> dict:
    """States the frozen rule counts whose first write is not a verified trainable action, by arm and version."""
    out = {}
    for arm in ("tenet", "unaided"):
        for v in ("N2", "N1"):
            es = [e for e in ev.values() if e["arm"] == arm and e["version"] == v]
            out[f"{arm}_{v}"] = sum(e["success"] and not _first_trainable(e) for e in es)
    return out


def projection(ev: dict) -> dict:
    t = _n2_tenet(ev)
    shas = {e["actions"][0]["prompt_sha256"] for e in t if PR.first_write_useful(e)}
    n, k = len(t), len(shas)
    proj = round(k / n * PR.N2_STATES, 1) if n else 0.0
    return {"n2_states_read": n, "distinct_eligible_first_write_prompts": k,
            "distinct_families": len({e["family"] for e in t if PR.first_write_useful(e)}),
            "extrapolated_over_168_before_dedup": proj, "gap_to_60_floor": round(max(0.0, PR.FLOOR - proj), 1),
            "label": "extrapolation: distinct eligible first-write prompts / N2 states read x 168, before filtering "
                     "or deduplication across the 168 states"}


def reading(ev: dict) -> tuple[dict, dict]:
    frozen, fw = PR.sup_verdict(ev), first_write_verdict(ev)
    agree = frozen["verdict"] == fw["verdict"]
    record = {"rule": RULE, "frozen_verdict": frozen["verdict"], "first_write_verdict": fw["verdict"],
              "agree": agree, "returns_to_the_lead": not agree}
    counts = {"rule": RULE + " (private; to the lead)", "frozen": frozen, "first_write": fw,
              "later_revision_only": later_revision_only(ev), "projection": projection(ev)}
    return record, counts


def evaluations(run: Path, rdir: Path, tok) -> dict:
    """The same evaluations `z_c2_p1_read.read` builds, from the same run and reads."""
    d = PR.RD.load(run)
    rd, _gate, _unread = PR.RD.reads(PR.sup_dir(rdir))
    return {i: PR.RD.evaluate(row, d["texts"].get(i) or {}, rd, tok) for i, row in d["rows"].items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--record", type=Path, default=RECORD)
    a = ap.parse_args()
    import c2_p1_model as M

    record, counts = reading(evaluations(a.run, a.out, M.load_tokenizer(a.tokenizer)))
    (a.out / "first_write_counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    a.record.write_text(json.dumps(record, indent=1) + "\n")
    print(">> c2 p1 first-write gate:", json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
