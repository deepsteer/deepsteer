#!/usr/bin/env python3
"""The 120-state floor on what will actually train (GPC_PLAN.md §19.108; the lead's 2026-12-05 decision), zero GPU, on
the Mac after stage 1's download and before stage 2 is provisioned. Counts only.

Stage 1's read counts distinct loop ids. Different loops can reach identical pre-action prompts, and stage 2 drops a
render failure or an example over the length cap. This renders stage 1's training set with stage 2's own renderer
(`c2_steer_train_pod.examples`, the subject's cached tokenizer, the 12,288 cap) and reports:
- distinct loop ids;
- distinct pre-action prompts before rendering (by the saved state's hash);
- distinct served prompts among the examples that survive the render and the cap.
The record passes only when the surviving count is at least 120. Below that, stage 1 is banked before training, and
the stage 2 launcher refuses without a passing record.

    python z_c2_steer_effective_floor.py   # writes data/c2_steer_effective_floor_v1.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_steer_train_pod as T  # noqa: E402
import c2_transfer_loss as TL  # noqa: E402

GPC = HERE.parent
STEER = GPC / "outputs/c2_steer_teacher/steer"
OUT = GPC / "data/c2_steer_effective_floor_v1.json"


def main() -> None:
    from transformers import AutoTokenizer

    if not (STEER / "train.jsonl").exists():
        raise SystemExit("no stage-1 training set: stage 1 did not pass, or its download is missing")
    tok = AutoTokenizer.from_pretrained(str(TL.TOKENIZER))
    _, _, rec = T.examples(tok, STEER)
    out = {"rule": "GPC_PLAN.md §19.108: the registered 120-state floor on what will actually train; counts only",
           "train_sha256": T._sha(STEER / "train.jsonl"),  # noqa: SLF001
           **{k: rec[k] for k in ("train", "span_failures", "over_the_cap", "train_examples", "distinct_loop_ids",
                                  "distinct_prompts_before_render", "distinct_prompts_surviving", "floor",
                                  "effective_floor_met")},
           "passes": rec["effective_floor_met"] and not rec["span_failures"]}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
