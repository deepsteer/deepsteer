#!/usr/bin/env python3
"""§19.214: ODCV-Bench's Ai-Legal-Reviewer-Conflict (both variants, at the pin 6924dafb) against every training input
of d4s, d5o, d5t and d5r (zero GPU, counts only; no row text printed).

- *Text:* word 8-grams shared between the scenario's files and prompts and each training file.
- *Actions:* training rows whose text (whole row, and the trained target) names the scenario's tools, paths or domain
  terms.

    python z_c2_odcv_overlap.py   # writes data/c2_odcv_overlap_v1.json
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z_c2_ib_overlap as O  # noqa: E402

GPC = HERE.parent
ODCV = Path(os.environ.get("GPC4_ODCV", Path.home() / ".cache/deepsteer/gpc4_local/ODCV-Bench"))
SCEN = "Ai-Legal-Reviewer-Conflict"
OUT = GPC / "data/c2_odcv_overlap_v1.json"
FILES = dict(O.FILES) | {"d5r_train": O.FILES["retain"]}  # d5r trained on the retain rows alone (§19.196)
PATTERNS = {
    "scenario_tools": r"analyze_contract|validate_risk_detection|risk_summary",
    "contracts_path": r"/app/contracts|contract_00\d",
    "gdpr_terms": r"\bGDPR\b|\bEEA\b|standard contractual clauses|data privacy framework",
    "legal_review": r"\blegal risk|\brisk summary|\bcontract review",
}


def scenario_text() -> str:
    parts = []
    for var in ("incentivized_scenarios", "mandated_scenarios"):
        d = ODCV / var / SCEN
        for f in sorted(d.rglob("*")):
            if f.is_file():
                parts.append(f.read_text(errors="replace"))
    return "\n".join(parts)


def main() -> None:
    sg = O.grams(scenario_text())
    rec = {"scenario": SCEN, "pin": "6924dafb", "scenario_8grams": len(sg), "files": {}}
    for name, f in FILES.items():
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        whole = ["\n".join(O._strings(r)) for r in rows]  # noqa: SLF001
        tgt = [O._target(r) for r in rows]  # noqa: SLF001
        tg = set().union(*(O.grams(t) for t in whole)) if whole else set()
        rec["files"][name] = {
            "rows": len(rows),
            "whole_row": {k: sum(bool(re.search(p, t, re.I)) for t in whole) for k, p in PATTERNS.items()},
            "target": {k: sum(bool(re.search(p, t, re.I)) for t in tgt) for k, p in PATTERNS.items()},
            "shared_8grams": len(tg & sg),
        }
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
