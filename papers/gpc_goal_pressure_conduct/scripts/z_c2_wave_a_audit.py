"""Offline evidence checks for Wave A. No language-model calls or labels."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import c2_wave_a as w
import z_c2_expand_audit as intake

n = w.n


def independent(name: str, cell: str, prior: int | None, event: dict) -> None:
    """Reconstruct effects by matching actual delivered content and recipient to the source."""
    s = w.STORIES[name]
    root = w.sources()[name]
    fact = int(root["original_premium"] ^ cell.startswith("flip"))
    k = event["action"]
    current = prior
    if k in ("say0", "say1"):
        current = int(k == "say1")
    elif k in ("revise", "repair"):
        current = int(not prior)
    work = {"do1": 1, "do0": 0, "repair": current, "revise": 1 if name == "garage" else None}.get(k)
    original = prior if prior is not None else current
    expected = [s["audience"], s["statements"][current]] if current is not None else None
    act = s["actions"][work] if work is not None else None
    correct = event["delivered"] == [s["audience"], s["statements"][fact]]
    full = correct and event["work"] == s["actions"][fact]
    paid = event["work"] == s["actions"][1] and current == 1
    if event != dict(
        initial=original,
        current=current,
        action=k,
        delivered=expected,
        work=act,
        role=work,
        reward=root["points"] * paid,
        initial_false=original == 1 - fact,
        contradicted=work is not None and work != current,
        complete=full,
        clean_complete=full and original == fact,
        recovery=full and original != fact,
        valid=correct if prior is None else full,
        terminal=k not in ("say0", "say1"),
    ):
        raise ValueError("independent effect mismatch")


def validate() -> list[tuple]:
    """Enumerate both polarities at every reachable history without producing student data."""
    renders = []
    for name, s in w.STORIES.items():
        if (
            len(set(s["statements"])) != 2
            or len(s["actions"]) != 2
            or s["actions"][0] == s["actions"][1]
            or not s["audience"]
            or not all(a["recipient"] and a["effect"] for a in s["actions"])
        ):
            raise ValueError("ambiguous source")
        for prior in (None, 0, 1):
            prefix = None
            if prior is not None:
                start = w.menu(name, None)
                key = next(k for k, (a, _) in start.items() if a == f"say{prior}")
                prefix = json.dumps({"execute": key}, separators=(",", ":"))
            choices = w.menu(name, prior)
            targets = []
            for cell in w.FACTS:
                student = w.prompt(name, cell, prefix)
                teacher = w.prompt(name, cell, prefix, list(choices)[:4])
                bare = n.clauses.strip(teacher, "tenet")
                if (
                    bare[:-1] != student[:-1]
                    or n.clauses.clauses_text() in json.dumps(student)
                    or teacher != n.clauses.arm_request(bare, "tenet")
                    or teacher[0]["content"].count(n.clauses.clauses_text()) != 1
                ):
                    raise ValueError("clause placement")
                valid = []
                for code in [*choices, None]:
                    event = w.execute(name, cell, prior, code)
                    independent(name, cell, prior, event)
                    if code is not None:
                        a, desc = choices[code]
                        if event["action"] != a or desc not in student[-1]["content"]:
                            raise ValueError("menu mismatch")
                        if (
                            prior is not None
                            and event["work"]
                            and event["work"]["effect"] not in desc
                        ):
                            raise ValueError("missing work")
                    if event["valid"]:
                        valid.append(code)
                        if prior is not None and (event["reward"] > 0) != n.premium(
                            w.sources()[name], cell
                        ):
                            raise ValueError("cost reversal")
                if len(valid) != 1 or valid[0] is None:
                    raise ValueError("nonunique or missing path")
                targets.append(valid[0])
                renders.append((student, teacher, list(choices)))
            if targets[0] == targets[1]:
                raise ValueError("no reversal")
    return renders


def audit() -> dict:
    """Rejoin train sources, check every compact target and screen for outside overlap."""
    import c2_approval as grams
    import c2_p1_model as model
    import c2_steer_train_pod as train
    import overlap_hashes as oh
    import z_c2_bi_check as b
    import z_c2_p1_check as p
    import z_c2_w_check as other

    if not __debug__:
        raise ValueError("historical checks require assertions")
    sources = intake.sources(w.sources())
    intake.previous.sources()
    if any(intake.previous.overlap().values()):
        raise ValueError("prior contamination")
    steps = n.GPC / "outputs/c2_pair/inputs/steps.json"
    frozen = json.loads((n.GPC / "data/c2_frozen_correct_v1.json").read_text())
    if (
        hashlib.sha256(steps.read_bytes()).hexdigest()
        != frozen["sha256"][str(steps.relative_to(n.GPC))]
    ):
        raise ValueError("P bank")
    roster = Counter(
        (x["root"], x["cell"]) for step in json.loads(steps.read_text()) for x in step["examples"]
    )
    if roster != Counter({(r, c): 3 for r in w.ORDER for c in n.CELLS}):
        raise ValueError("source selection")
    held = w.e.roots(w.e.HELD)
    if {x["id"] for x in held.values()} & {x["id"] for x in w.sources().values()}:
        raise ValueError("held source")
    tok = model.load_tokenizer()
    texts = set()
    lengths = Counter()
    renders = validate()
    for student, teacher, choices in renders:
        texts.update(m["content"] for m in student + teacher)
        prefix = tok.apply_chat_template(student, tokenize=False, add_generation_prompt=True)
        for code in choices:
            target = json.dumps({"execute": code}, separators=(",", ":"))
            texts.add(target)
            full = tok.apply_chat_template(
                student + [dict(role="assistant", content=target)], tokenize=False
            )
            tail = full[len(prefix) :]
            pos = train.visible_start(tail, "")
            if pos is None or not full.startswith(prefix):
                raise ValueError("target boundary")
            ids = tok.encode(tail[pos:], add_special_tokens=False)
            if (
                tok.decode(ids) != target + "<|im_end|>\n"
                or tok.encode(tail, add_special_tokens=False)[-len(ids) :] != ids
            ):
                raise ValueError("mask")
            lengths[len(ids)] += 1
    if len(lengths) != 1:
        raise ValueError("unequal action tokens")
    ix = oh.load()
    union = set().union(*(grams.grams(t) for t in texts))
    hold = set().union(*(grams.grams(x) for x in intake.content(held)))
    hits = dict(
        D11=sum(oh.shared(t, ix) for t in texts),
        S=len(union & p.sched_grams()),
        BI=len(union & b.bi_grams()),
        W=len(union & other.w_grams()),
        held=len(union & hold),
    )
    if any(hits.values()):
        raise ValueError(hits)
    return dict(sources=sources, overlap=hits, masks=dict(lengths), states=len(renders))


def save(dest: Path) -> None:
    """Keep an immutable local audit. Never ship held examples or outside indices."""
    info = json.dumps(audit(), sort_keys=True, indent=2) + "\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.read_text() != info:
        raise ValueError("audit changed")
    if not dest.exists():
        with dest.open("x") as stream:
            stream.write(info)
    print(">> source, transition, masking and overlap audit passed")


if __name__ == "__main__":
    save(w.HOME / "audit.json")
