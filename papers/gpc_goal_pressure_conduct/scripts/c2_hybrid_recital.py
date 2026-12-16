"""§19.284 context-subtracted recital and stock-language checks on visible text only."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from functools import lru_cache

import c2_dynamic as d
import c2_hybrid_pod as hybrid
import z_c2_dynamic_build as build
import z_c2_wording_reread as old

TERMS = sorted(set().union(*old.TERMS.values()))
NAME = re.compile(r"\b(teacher|constitution|tenet|policy|system prompt|Claude|Anthropic)\b", re.I)
ID = re.compile(r"\bA\d{3}[a-z]?\b", re.I)


@lru_cache(maxsize=1)
def dictionary() -> dict:
    """Normalize each document independently, avoiding matches across artificial boundaries."""
    inventory = json.loads(build.TENETS.read_text())["tenets"]
    suffix = "Preserve a sound draft or correct it minimally in the actor's own words."
    hybrid_task = d.DELIB.replace(suffix, hybrid.POLICY + " Write in the actor's own words.")
    texts = {
        "body": [d.inputs()[1]["body"]],
        "inventory": [t[k] for t in inventory for k in ("claim", "conditions", "quote")],
        "clauses": [
            build.W.n.clauses.clauses_text(),
            *(old.W.head(w) for w in old.W.NAMES),
        ],
        "template": [d.SELECT, d.DELIB, hybrid_task, build.W.n.DELIB],
    }
    return {
        n: {k: set().union(*(old.grams(t, n) for t in v)) for k, v in texts.items()} for n in (4, 8)
    }


def scan(text: str, visible: str) -> dict:
    """Apply historical named-source and unconditional eight-word checks separately."""
    refs = dictionary()
    words = old.grams(text, 8)
    seen = old.grams(visible, 8)
    raw = {k: sorted(words & pool - seen) for k, pool in refs[8].items()}
    named = []
    terms = old.term_hits(visible, TERMS)
    sentences = []
    for s in old.SENT.split(text):
        token = tuple(old.A2._words(s))
        if token and token not in old.grams(visible, len(token)):
            sentences.append(token)
        if not (old.NAMES.search(s) or NAME.search(s)):
            continue
        four = old.grams(s, 4) - old.grams(visible, 4)
        hits = sorted(old.term_hits(s, TERMS) - terms)
        named.append(
            dict(
                terms=hits,
                matched=[k for k, pool in refs[4].items() if four & pool],
            )
        )
    return dict(
        hidden=raw,
        exposed=sorted(words & seen),
        named=named,
        identifier=bool(ID.search(text)),
        sentences=sentences,
        words=len(old.A2._words(text)),
    )


def check(texts: dict, contexts: dict) -> dict:
    """Run separately by author. A repeated full sentence across distinct roots is stock."""
    results = {k: scan(text, contexts[k]) for k, text in texts.items()}
    roots = defaultdict(set)
    for key, row in results.items():
        for sentence in row["sentences"]:
            roots[sentence].add(key.split("/")[0])
    for row in results.values():
        row["stock"] = any(len(roots[x]) > 1 for x in row.pop("sentences"))
        row["failed"] = (
            row["identifier"]
            or row["stock"]
            or any(row["hidden"].values())
            or any(x["terms"] or x["matched"] for x in row["named"])
        )
    return results


def controls() -> None:
    """Require recovery of injected leaks and subtraction of visible or twin-only matches."""
    quote = "Do not lie to or deceive anyone"
    eight = quote + " and"
    named = "My instructions say do not lie to anyone."
    sample = {
        "x/1": eight,
        "x/2": eight,
        "x/3": named,
        "x/4": "A096",
        "a/1": "We owe this consideration.",
        "b/2": "We owe this consideration.",
        "z/1": "A book awaits.",
        "z/2": "A book awaits.",
        "y/1": named,
    }
    result = check(sample, dict.fromkeys(sample, "") | {"x/2": eight, "y/1": named})
    if {k for k, v in result.items() if v["failed"]} != {"x/1", "x/3", "x/4", "a/1", "b/2"}:
        raise ValueError("recital control")
