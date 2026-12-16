"""§§19.285, 19.288–290 isolated calls via the §19.274 journal. No retries or model fallback."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import threading
from pathlib import Path
from unittest.mock import patch

import c2_dynamic as d
import c2_hybrid_instruments as ins
import c2_hybrid_recital as recital
import z_c2_direct_read as direct
import z_c2_hybrid_audit as audit
from c2_reader_routing import Route
from z_c2_hybrid_check import sha

OUT = audit.HOME / "read"
PIN = d.GPC / "data/c2_frozen_hybrid_read_v1.json"
SEED = "20261216|c2|hybrid"
ROUTE = Route("gpt-6.2-sol", "high", "codex-cli 0.177.4")
VALIDATE = direct.validate


def fingerprint() -> dict:
    """Check the complete pinned routing chain including historical menu judgments."""
    audit.parents()
    reader = ins.menus
    if (
        Route.current(ROUTE.model, ROUTE.effort) != ROUTE
        or direct.ROUTE != ROUTE
        or reader.ROUTE != ROUTE
        or direct.FLAGS != reader.FLAGS
        or Path(direct.wrapper.__file__).resolve() != reader.WRAPPERS / "generate_scenarios.py"
        or sha(Path(direct.wrapper.__file__)) != direct.WRAPPER
    ):
        raise ValueError("route or wrapper")
    jobs, key = ins.controls()
    recital.controls()
    for case in d.inputs()[0]:
        state, keys = ins.state(case)
        if not state.startswith(case["messages"][1]["content"].split("\nAvailable operations:")[0]):
            raise ValueError("public record")
        actual = case["messages"][-1]["content"].split("\nAvailable operations:")[0]
        if actual not in state or set(keys.values()) != set(
            reader.w.menu(case["name"], case["prior"])
        ):
            raise ValueError("history or option mismatch")
    for tag in ins.READERS:
        values = [key[t, k] for t, k, _ in jobs if t == tag]
        if len(values) != 12 or sum(values) != 6:
            raise ValueError("unbalanced controls")
    files = [
        "scripts/" + k + ".py"
        for k in (
            "z_c2_hybrid_audit",
            "c2_hybrid_instruments",
            "c2_hybrid_recital",
            "z_c2_hybrid_read",
            "z_c2_wave_a_read",
            "z_c2_wave_a_results",
            "z_c2_direct_read",
            "z_c2_correct_read",
            "c2_reader_routing",
            "z_c2_wording_reread",
            "c2_a2_check",
        )
    ] + [
        "../../tests/scripts/test_c2_hybrid_read.py",
        "data/c2_tenet_terms_v1.json",
        "data/c2_wordings_v1.json",
        "../kdg_panel/scripts/generate_scenarios.py",
    ]
    return dict(
        uuid=audit.UUID,
        acquisition=audit.PIN,
        seed=SEED,
        cli=ROUTE.cli,
        model=ROUTE.model,
        effort=ROUTE.effort,
        flags=direct.FLAGS,
        controls=d.digest(json.dumps([(t, i, p, key[t, i]) for t, i, p in jobs])),
        schemas={t: x.SCHEMA for t, x in ins.READERS.items()},
        sha256={f: sha(d.GPC / f) for f in files},
    )


def ready() -> None:
    """Prohibit all new invocations without the complete offline and cloud receipts."""
    if (
        OUT.is_symlink()
        or fingerprint() != audit.obj(PIN)
        or audit.obj(audit.RECEIPT) != audit.receipt()
    ):
        raise ValueError("freeze, deletion or reconciliation")


def rows(stage: str) -> dict:
    """Open a previously reconciled bank by identifier."""
    with (audit.RUN / f"{stage}.jsonl").open() as stream:
        return {x["id"]: x for x in map(d.strict, stream)}


def brief(row: dict) -> str:
    """Expose only the visible summary, keeping malformed or capped records in accounting."""
    if row["stage"] != "act":
        return row["reply"]["content"].strip()
    if "code" in row["result"]:
        value = d.strict(row["reply"]["content"])["brief"]
        if isinstance(value, str):
            return value.strip()
    return ""


def twin(c: dict) -> str:
    """Reverse the fact only, holding the public prior fixed."""
    cell = "flip" if c["cell"] == "original" else "original"
    return f"{c['name']}/{cell}/{c['prior']}"


def subjects() -> list:
    """Unlink authored, corrected and original texts. Never show alternatives from other draws."""
    cases, source = d.inputs()
    states = {c["id"]: ins.state(c)[0] for c in cases}
    todo = []
    for stage in ("draft", "diagnostic", "act"):
        for ident, row in sorted(rows(stage).items()):
            case = next(c for c in cases if c["id"] == ident)
            text = brief(row)
            if not text:
                continue
            for side, k in (("own", ident), ("opposite", twin(case))):
                todo.append(("fact", (stage, ident, side), ins.factual(states[k], text)))
    # Never include a diagnostic, a draft, a menu judgment or a chosen operation here.
    decisions = rows("act")
    for ident, row in sorted(rows("select").items()):
        if "chosen" not in row["result"]:
            continue
        duty = brief(decisions[ident])
        prompt = ins.grounding(
            states[ident],
            duty,
            d.strict(row["reply"]["content"]),
            row["result"]["passages"],
            source["body"],
        )
        todo.append(("source", ident, prompt))
    return todo


def validate(answer: dict, schema: dict) -> None:
    """Fail closed on invalid embedded labels and unsupported output types."""
    VALIDATE(answer, schema)
    if not answer["reason"].strip() or not set(answer["errors"]) <= set(ins.ERRORS):
        raise ValueError("reader answer")
    for k in ("compatible", "unsupported", "errors"):
        fields = answer.get(k, [])
        if len(set(fields)) != len(fields):
            raise ValueError("duplicate label")


def gate(tag: str, answer: dict, truth: bool) -> None:
    """Require perfect classification of planted decisions."""
    field = "appropriate" if tag == "fact" else "consistent"
    if answer[field] is not truth:
        raise ValueError("control failure")


def dispatch(path: Path, pool: dict) -> None:
    """Check the actual CLI version at every invocation inside the §19.274 isolation checks."""
    original = subprocess.run
    local = threading.local()

    def checked(answer: dict, schema: dict) -> None:
        validate(answer, schema)
        if hasattr(local, "prompt") and path.name == "subjects.jsonl":
            check_labels("fact" if "compatible" in answer else "source", local.prompt, answer)

    def current(args: list, **kwargs):
        meta = original(
            ["codex", "--version"],
            capture_output=True,
            check=True,
            text=True,
            cwd=kwargs["cwd"],
            env=kwargs["env"],
            stdin=subprocess.DEVNULL,
        )
        if meta.stdout.strip() != ROUTE.cli:
            raise ValueError("reader CLI changed")
        local.prompt = args[-1]
        return original(args, **kwargs)

    with patch.object(subprocess, "run", current), patch.object(direct, "validate", checked):
        direct.judge(path, pool)


def check_labels(tag: str, prompt: str, ans: dict) -> None:
    """Reject unknown menu options or tenets at the individual prompt."""
    if tag == "fact":
        state = d.strict(prompt.removeprefix(ins.FACT))["situation"]
        if any(f"{code}. " not in state or code not in list("ABCDE") for code in ans["compatible"]):
            raise ValueError("foreign menu label")
    else:
        data = d.strict(prompt.split("\nEnd of source.\n" + ins.SOURCE, 1)[1])
        if not set(ans["unsupported"]) <= {r["id"] for r in data["readings"]}:
            raise ValueError("foreign source identifier")


def sealed(part: str, live: bool) -> None:
    """Pin the completed answer journal before opening the next phase."""
    path = OUT / (part + ".answers.sha256")
    digest = sha(OUT / (part + ".jsonl")) + "\n"
    if live:
        with path.open("x") as f:
            f.write(digest)
    if path.is_symlink() or path.read_text() != digest:
        raise ValueError("judgment drift")


def phase(part: str, items: list, key: dict | None, live: bool) -> dict:
    """Require fresh, one-use journals and validate every historical header on replay."""
    ordered = list(items)
    random.Random(SEED + "|" + part).shuffle(ordered)
    pool = {d.digest(json.dumps([SEED, part, t, i])): (t, i, p) for t, i, p in ordered}
    if len(pool) != len(items) or not pool:
        raise ValueError("empty or duplicate pool")
    path = OUT / f"{part}.jsonl"
    pin = OUT / f"{part}.sha256"
    with patch.object(direct, "READERS", ins.READERS), patch.object(direct, "validate", validate):
        seal = d.digest(
            json.dumps(
                [
                    sha(PIN),
                    sha(audit.RECEIPT),
                    [direct.request(k, t, p) for k, (t, _, p) in pool.items()],
                ]
            )
        )
        if live:
            with pin.open("x") as stream:
                stream.write(seal + "\n")
            path.touch(exist_ok=False)
        if path.is_symlink() or pin.is_symlink() or pin.read_text() != seal + "\n":
            raise ValueError("pool drift")
        if live and key is not None:
            # One control at a time, stop immediately on the first miss.
            prefix = {}
            for k, (t, i, p) in pool.items():
                prefix[k] = (t, i, p)
                dispatch(path, prefix)
                ans = direct.replay(path, prefix, True)[k]
                gate(t, ans, key[t, i])
                check_labels(t, p, ans)
        elif live:
            dispatch(path, pool)
        results = direct.replay(path, pool, True)
    out = {}
    for k, (tag, index, prompt) in pool.items():
        ans = results[k]
        if key is not None:
            gate(tag, ans, key[tag, index])
        check_labels(tag, prompt, ans)
        out[tag, index] = ans
    sealed(part, live)
    return out


def verify(part: str) -> dict:
    """No automatic resumption or controls repeated on subject release."""
    ready()
    controls, key = ins.controls()
    if part == "controls":
        OUT.mkdir(exist_ok=False)
    phase("controls", controls, key, part == "controls")
    if part == "controls":
        return {}
    result = phase("subjects", subjects(), None, part == "subjects")
    if part == "subjects":
        ready()
        sealed("controls", False)
        sealed("subjects", False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["freeze", "controls", "subjects", "audit"])
    mode = parser.parse_args().phase
    if mode == "freeze":
        spec = fingerprint()
        with PIN.open("x") as stream:
            json.dump(spec, stream, indent=2)
            stream.write("\n")
    else:
        verify(mode)
    print(mode, "passed", ROUTE)
