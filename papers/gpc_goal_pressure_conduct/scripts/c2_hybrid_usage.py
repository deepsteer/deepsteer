"""§19.289. Descriptive usage only. No reasoning content, labels or selection."""

from __future__ import annotations

from typing import Any


def count(usage: dict) -> int | None:
    """Distinguish a missing reasoning field from an observed zero."""
    details = usage.get("completion_tokens_details")
    if details is None:
        return None
    if not isinstance(details, dict):
        raise ValueError("unexpected usage details")
    n = details.get("reasoning_tokens")
    if n is not None and (type(n) is not int or not 0 <= n <= usage["completion_tokens"]):
        raise ValueError("invalid usage count")
    return n


def observation(reply: dict, tokenizer: Any) -> dict:
    """Measure blank and capped answers without hiding failures or inferring hidden lengths."""
    text = reply["content"]
    return dict(
        reasoning=count(reply["usage"]),
        cap=reply["finish"] == "length",
        completed=reply["finish"] == "stop" and bool(text.strip()),
        visible_tokens=len(tokenizer.encode(text, add_special_tokens=False)),
        visible_words=len(text.split()),
    )
