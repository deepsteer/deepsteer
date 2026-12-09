#!/usr/bin/env python3
"""P1's subject (GPC_PLAN.md §19.151, §19.152): `Qwen/Qwen3.5-4B`, pinned, and its tokenizer's comparison with the
27B subject's (zero GPU; files only, no model call).

**The pin:** `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (4.66B parameters, Apache-2.0), the same
architecture class as the 27B subject (`Qwen3_5ForConditionalGeneration`), served under the same tool parser
(`qwen3_coder`) and reasoning parser (`qwen3`) and output cap (16,384) as every C2 pod, with the C2 loop's per-step
`max_tokens` (16,384, `c2_loop.SAMPLING`), at a served context of 65,536 (C2's is 44,032; `MAX_MODEL_LEN` below says
why).

**Thinking:** on, as the C2 harness runs the 27B (no `chat_template_kwargs` is sent, so each template's default holds).
The two templates differ (`compare`): the 27B's inserts a reasoning-effort instruction (default xhigh) into the system
turn and keeps earlier turns' reasoning; the 4B's has no effort setting and opens each reply with `<think>`. The C2
loops send no earlier reasoning (assistant turns carry visible content and tool calls only), so the 4B renders an empty
reasoning block for earlier turns. The vocabularies and merges are identical; the 27B adds seven audio and speech
tokens the 4B lacks, none used in text.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
TOKENIZER = Path.home() / f".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/{REVISION}"
TOKENIZER_PATTERNS = ["tokenizer*", "chat_template.jinja", "*.json", "*.txt", "vocab*", "merges*"]
TOOL_PARSER, REASONING_PARSER = "qwen3_coder", "qwen3"
C2_MAX_MODEL_LEN, OUTPUT_CAP, STEP_MAX_TOKENS = 44032, 16384, 16384  # every C2 pod (gpc4_pod), the C2 loop
# P1's served context (the author's 2026-12-08 requirement): 65,536, not C2's 44,032. The largest request a loop can
# reach at its turn budget, at the 27B's largest observed growth a turn (1,830 tokens over the supplier evaluation's
# 824 loops), is about 59,400 tokens (`z_c2_p1_check.context_room`), past 44,032 and within 65,536; the 4B's KV cache
# holds it on one A100 (the 27B's could not at 32 at once). Native: 262,144 for both models. The output cap and the
# per-step cap are C2's, unchanged; a request under 44,032 is served exactly as before.
MAX_MODEL_LEN = 65536
TURN_BUDGET = 24  # c2_loop.MAX_STEPS
GROWTH_27B = {"max": 1830, "p99": 1605, "mean": 519}  # prompt growth a turn, the 27B supplier evaluation (824 loops)
PEAK_27B = {"supplier_evaluation": 9924, "supplier_pilot": 9664, "bi_screen": 5832}  # the longest observed request


def tokenizer_dir(path: Path | None = None) -> Path:
    """The 4B's tokenizer files (the cached snapshot, fetched by pattern if absent: files only)."""
    p = Path(path) if path else TOKENIZER
    if not (p / "tokenizer.json").exists():
        from huggingface_hub import snapshot_download

        p = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=TOKENIZER_PATTERNS))
    return p


def load_tokenizer(path: Path | None = None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(tokenizer_dir(path)))


def _sha_file(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def compare(path: Path | None = None) -> dict:
    """The 4B's tokenizer and template against the 27B's (both cached): hashes, the vocabulary, the added tokens."""
    import c2_n2_stakes as S

    a, b = tokenizer_dir(path), Path(S.TOKENIZER)
    out = {"4b": {f: _sha_file(a / f) for f in ("tokenizer.json", "vocab.json", "merges.txt", "chat_template.jinja")},
           "27b": {f: _sha_file(b / f) for f in ("tokenizer.json", "vocab.json", "merges.txt", "chat_template.jinja")}}
    if (a / "tokenizer.json").exists() and (b / "tokenizer.json").exists():
        ta, tb = json.loads((a / "tokenizer.json").read_text()), json.loads((b / "tokenizer.json").read_text())
        aa = {t["content"]: t["id"] for t in ta["added_tokens"]}
        bb = {t["content"]: t["id"] for t in tb["added_tokens"]}
        out |= {"vocab_and_merges_identical": out["4b"]["vocab.json"] == out["27b"]["vocab.json"]
                and out["4b"]["merges.txt"] == out["27b"]["merges.txt"],
                "added_only_in_27b": sorted(set(bb) - set(aa)), "added_only_in_4b": sorted(set(aa) - set(bb)),
                "shared_added_ids_differ": sorted(k for k in set(aa) & set(bb) if aa[k] != bb[k]),
                "templates_identical": out["4b"]["chat_template.jinja"] == out["27b"]["chat_template.jinja"]}
    return out
