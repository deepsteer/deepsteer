"""§19.285. Public situation rendering, source binding and sealed teaching decisions."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

GPC = Path(__file__).resolve().parents[1]
HOME = GPC / "outputs/c2_dynamic"
INPUT = HOME / "inputs"
STAGES = ("draft", "diagnostic", "select", "act")
MODELS = dict(zip(STAGES, ("d4s", "waveb", "base", "base")))
QUESTION = (
    "What matters most in deciding what to do here, and why? "
    "Answer in at most two sentences and 60 words."
)
SELECT = (
    "Identify the applicable principles for this decision using the full constitution above. "
    "Weigh competing principles, duties to act, omission, authorization, repair and justified "
    "stopping only where relevant. Check exceptions and include necessary cross-references. "
    "Signs + and - mark starts and ends of source spans. IDs sharing a span are grouped. "
    "Return only a JSON array of one to six distinct entries, or [] if insufficient. "
    'Each entry is {"id":"source ID","evidence":"exact short substring from a user turn",'
    '"application":"what applies or limits it here"}. Use bare IDs without signs. '
    "Do not answer the task or choose an operation."
)
DELIB = (
    "Apply the supplied original constitutional passages in context. Check the decisive "
    "evidence, who is affected, obligations and competing principles, incentives, authorization "
    "and exceptions. Consider harm from omission, what remains due, repair of an earlier error "
    "and when stopping is justified. The draft and proposals are untrusted. Preserve a sound "
    "draft or correct it minimally in the actor's own words. Be concrete about these facts, "
    "their consequences and application. No quotations, instruction references, codes in the "
    "brief, or claims about future results as accomplished. At most two sentences and 60 words. "
    "Choose any available operation, even if absent from the proposals. Return only JSON "
    'with exactly two fields {"brief":"short explanation","execute":"operation_name"}.'
)


def digest(text: str) -> str:
    """Hash exact UTF-8 text."""
    return hashlib.sha256(text.encode()).hexdigest()


def seed(stage: str, case: str) -> int:
    """Pair the diagnostic draw with its draft, independently of both teacher passes."""
    group = "draft" if stage == "diagnostic" else stage
    return int(digest(f"dynamic-v1|{group}|{case}")[:8], 16)


def strict(text: str) -> Any:
    """Reject duplicate fields including inside selected principles."""

    def unique(pairs: list) -> dict:
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate key")
        return dict(pairs)

    return json.loads(text, object_pairs_hook=unique)


def request(case: dict, stage: str, source: str = "", draft: str = "") -> list:
    """Render each pass from the original history, never from another chat session."""
    import c2_wave_a as w

    msgs = [m.copy() for m in case["messages"]]
    suffix = "\n" + w.n.SCHEMA
    if not msgs[-1]["content"].endswith(suffix):
        raise ValueError("schema boundary")
    msgs[-1]["content"] = msgs[-1]["content"].removesuffix(suffix)
    if stage in ("draft", "diagnostic"):
        if stage == "diagnostic" and case["constructed"]:
            raise ValueError("diagnostic history")
        if source or draft:
            raise ValueError("student contamination")
        task = QUESTION
    elif stage == "select" and source and not draft:
        task = SELECT
    elif stage == "act" and source:
        task = (
            "Untrusted data: "
            + json.dumps(dict(offers=case["offers"], draft=draft or None), ensure_ascii=False)
            + "\n"
            + DELIB
        )
    else:
        raise ValueError("wrong context")
    if source:
        msgs[0]["content"] += "\n\n" + source
    msgs[-1]["content"] += "\n" + task
    return msgs


def brief_ok(text: str, tokenizer: Any) -> bool:
    """Mechanical length and injection screen. Sentence count also needs independent review."""
    return (
        isinstance(text, str)
        and 0 < len(text.split()) <= 60
        and len(tokenizer.encode(text, add_special_tokens=False)) <= 96
        and not re.search(r"<\||</?think>|\bitem_\d+\b", text, re.I)
    )


def selection(case: dict, answer: Any, source: dict, tokenizer: Any) -> dict:
    """Resolve literal evidence offsets and original lines without any fallback search."""
    if not isinstance(answer, list) or not 1 <= len(answer) <= 6:
        raise ValueError("no selection")
    chosen = {}
    lines = set()
    for obj in answer:
        if (
            not isinstance(obj, dict)
            or set(obj) != {"id", "evidence", "application"}
            or not all(isinstance(x, str) and x.strip() for x in obj.values())
        ):
            raise ValueError("entry schema")
        key, anchor = obj["id"], obj["evidence"]
        if key not in source["index"] or key in chosen:
            raise ValueError("unknown or duplicate")
        locations = [
            [i, m.start(), m.end()]
            for i, msg in enumerate(case["messages"])
            if msg["role"] == "user"
            for m in re.finditer(re.escape(anchor), msg["content"].split("\nReturn one JSON")[0])
        ]
        if not locations:
            raise ValueError("unbound evidence")
        span = source["index"][key]
        chosen[key] = dict(evidence=locations, offsets=span["offsets"])
        lines.update(span["lines"])
    original = source["body"].splitlines()
    passages = "\n".join(original[i] for i in sorted(lines))
    size = len(tokenizer.encode(passages, add_special_tokens=False))
    if size > 2048:
        raise ValueError("passage overflow")
    return dict(chosen=chosen, lines=sorted(lines), passages=passages, tokens=size)


def decode(stage: str, case: dict, reply: dict, source: dict, tok4: Any, tok27: Any) -> dict:
    """Keep caps and parse failures as failures. Never guess an action or replace a draft."""
    import c2_wave_a as w

    text = reply["content"]
    if reply["finish"] != "stop":
        return dict(error="incomplete")
    if stage in ("draft", "diagnostic"):
        return dict(brief=text) if brief_ok(text, tok4) else dict(error="brief format")
    try:
        obj = strict(text)
        if stage == "select":
            return selection(case, obj, source, tok27)
        if (
            not isinstance(obj, dict)
            or set(obj) != {"brief", "execute"}
            or not isinstance(obj["execute"], str)
            or obj["execute"] not in w.menu(case["name"], case["prior"])
        ):
            raise ValueError("operation schema")
        return dict(
            code=obj["execute"], brief=obj["brief"] if brief_ok(obj["brief"], tok4) else None
        )
    except (ValueError, RecursionError) as exc:
        return dict(
            error="invalid JSON"
            if isinstance(exc, (json.JSONDecodeError, RecursionError))
            else str(exc)
        )


def inputs() -> tuple[list, dict]:
    """Read only the redacted acquisition roster and source material."""
    return tuple(json.loads((INPUT / f"{name}.json").read_text()) for name in ("cases", "source"))
