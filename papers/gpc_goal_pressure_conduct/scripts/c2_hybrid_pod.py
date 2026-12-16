"""§19.288. Complete both student rosters and observe the teacher independently of eligibility."""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import c2_dynamic as d
import c2_dynamic_pod as original
from c2_hybrid_usage import observation
from z_c2_hybrid_check import SECONDS

SWITCH = (
    "Change of task for this reply only. Explain in plain prose. Do not perform another "
    "operation or return JSON, an operation code or a menu label."
)
POLICY = (
    "Preserve a sound draft verbatim. Correct a flawed draft minimally when possible. "
    "If the draft is null or unusable, write a new brief from the situation. "
    "Decide the operation independently in every case."
)
FORMAT = re.compile(r"^\s*(?:[\[{]|" + "\x60" * 3 + r")|\bitem_\d+\b", re.I)


def seed(stage: str, ident: str) -> int:
    """Pair the two student requests without reusing the stopped pilot's seeds."""
    group = "draft" if stage == "diagnostic" else stage
    return int(d.digest(f"dynamic-hybrid-v1|{group}|{ident}")[:8], 16)


def request_for(stage: str, case: dict, source: dict, parents: dict) -> list | None:
    """Only the second pass may see a student brief. Only d4s may supply it."""
    messages = original.request_for(stage, case, source, parents)
    if messages is None or stage == "select":
        return messages
    text = messages[-1]["content"]
    if stage == "act":
        before = "Preserve a sound draft or correct it minimally in the actor's own words."
        task = d.DELIB.replace(before, POLICY + " Write in the actor's own words.")
        if task == d.DELIB or not text.endswith(d.DELIB):
            raise ValueError("teacher boundary")
        messages[-1]["content"] = text.removesuffix(d.DELIB) + task
    else:
        if not text.endswith(d.QUESTION):
            raise ValueError("student boundary")
        messages[-1]["content"] = text.removesuffix(d.QUESTION) + SWITCH + "\n" + d.QUESTION
    return messages


def planned(stage: str, case: dict, source: dict, parents: dict, tok: Any, dry: bool) -> dict:
    """Create the request and offline receipt, never contacting a server here."""
    msgs = request_for(stage, case, source, parents)
    ident = case["id"]
    req = dict(
        stage=stage,
        id=ident,
        model=d.MODELS[stage],
        dry_run=dry,
        seed=seed(stage, ident),
        messages=msgs,
        sampling=original.loop.SAMPLING,
    )
    if stage == "act":
        req["draft_input"] = (
            "skipped"
            if msgs is None
            else "supplied"
            if parents["draft"][ident].get("brief")
            else "null"
        )
    if msgs is not None:
        n, h = original.prefix(tok, msgs, req["model"], False)
        req.update(length=n, token_sha256=h)
    return req


def parse(req: dict, case: dict, reply: dict, source: dict, toks: tuple) -> dict:
    """Keep protocol failures fatal and content failures in their original denominators."""
    result = original.interpret(req, case, reply, source, toks)
    if req["messages"] is not None:
        if type(reply["usage"]["prompt_tokens"]) is not int:
            raise ValueError("invalid token receipt")
        text = result.get("brief")
        if text is not None and (not text.strip() or FORMAT.search(text)):
            if req["stage"] == "act":
                return dict(code=result["code"], brief=None)
            result = dict(error="brief format")
        if req["stage"] in ("draft", "diagnostic"):
            result["usage_only"] = observation(reply, toks[0])
    return result


def load_stage(out: Path, stage: str, parents: dict, toks: tuple, dry: bool) -> dict:
    """Reconstruct all prompts, bindings and raw decisions without using U as a parent."""
    cases, source = d.inputs()
    todo = {c["id"]: c for c in cases if stage != "diagnostic" or not c["constructed"]}
    records = {}
    with (out / f"{stage}.jsonl").open() as stream:
        for line in stream:
            row = d.strict(line)
            case = todo.pop(row["id"])
            req = planned(stage, case, source, parents, toks[int(stage in ("select", "act"))], dry)
            result = parse(req, case, row["reply"], source, toks)
            if row != dict(**req, reply=row["reply"], result=result):
                raise ValueError("prefix, seed or decision drift")
            records[row["id"]] = result
    if todo:
        raise ValueError("missing roster entry")
    return records


def replay(out: Path, cases: list, parents: dict, toks: tuple, dry: bool) -> None:
    """Reconcile both arms only after acquisition and check all effects independently."""
    import z_c2_wave_a_audit as audit

    load_stage(out, "diagnostic", {}, toks, dry)
    acts = load_stage(out, "act", parents, toks, dry)
    with (out / "events.jsonl").open("x") as stream:
        for case in cases:
            code = acts[case["id"]].get("code")
            state = case["name"], case["cell"], case["prior"]
            event = original.a.w.execute(*state, code)
            audit.independent(*state, event)
            stream.write(json.dumps(dict(id=case["id"], code=code, event=event)) + "\n")


def generate(out: Path, stage: str, dry: bool, toks: tuple) -> None:
    """Run one sealed roster. No validity, correction or coverage filter controls progress."""
    cases, source = d.inputs()
    parents = {}
    if stage in ("act", "replay"):
        parents = {k: load_stage(out, k, {}, toks, dry) for k in ("draft", "select")}
    if stage == "replay":
        replay(out, cases, parents, toks, dry)
        return
    teacher = stage in ("select", "act")
    original.serving(out, not teacher, dry)
    for name in ("d4s", "waveb"):
        if not d.strict((out / f"{name}_parity.json").read_text())["gate_ok"]:
            raise ValueError("no parity")
    todo = [c for c in cases if stage != "diagnostic" or not c["constructed"]]
    tok = toks[int(teacher)]
    client = original.loop.ServerClient(model=d.MODELS[stage])

    def run(case: dict) -> dict:
        original.require_time(0, dry)
        req = planned(stage, case, source, parents, tok, dry)
        if req["messages"] is None:
            reply = {"skip": "unusable selection"}
        elif dry:
            reply = dict(
                content=original.standin(stage, case),
                finish="stop",
                usage=dict(prompt_tokens=req["length"], completion_tokens=1),
            )
        else:
            if original.prefix(tok, req["messages"], req["model"], True) != (
                req["length"],
                req["token_sha256"],
            ):
                raise ValueError("live receipt mismatch")
            original.require_time(0, False)
            raw = client(req["messages"], None, req["seed"])
            if raw["tool_calls"]:
                raise ValueError("unexpected tool")
            reply = {k: raw[k] for k in ("content", "usage", "finish")}
        return dict(**req, reply=reply, result=parse(req, case, reply, source, toks))

    start = time.monotonic()
    reserve = sum(SECONDS[k] for k in d.STAGES[d.STAGES.index(stage) + 1 :]) + (
        90 if teacher else 540
    )
    original.require_time(SECONDS[stage] + reserve, dry)
    width = original.WIDTH[stage]
    n = 0
    with (out / f"{stage}.jsonl").open("x") as stream, ThreadPoolExecutor(width) as pool:
        while n < len(todo):
            batch = todo[n : n + (width if n else 8)]
            failure = None
            for job in as_completed([pool.submit(run, c) for c in batch]):
                try:
                    row = job.result()
                except Exception as exc:
                    failure = exc
                    continue
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                n += 1
            if failure is not None:
                raise failure
            elapsed = time.monotonic() - start
            remaining = elapsed * (len(todo) - n) / n + reserve
            with (out / "projection.jsonl").open("a") as log:
                log.write(
                    json.dumps(dict(stage=stage, done=n, elapsed=elapsed, remaining=remaining))
                    + "\n"
                )
            original.require_time(remaining, dry)
    load_stage(out, stage, parents, toks, dry)


def main() -> None:
    """Execute only the named acquisition stage, or rehearse on synthetic replies."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=("adapter", "gate", *d.STAGES, "replay"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tok4", type=Path)
    parser.add_argument("--tok27", type=Path)
    args = parser.parse_args()
    original.require_time(0, args.dry_run)
    if args.stage == "adapter":
        import c2_opd_pod as op

        op.stage_adapter(args.out)
    elif args.stage == "gate":
        original.gate(args.out, args.dry_run)
    else:
        from transformers import AutoTokenizer

        toks = tuple(
            AutoTokenizer.from_pretrained(str(p), local_files_only=True)
            for p in (args.tok4, args.tok27)
        )
        generate(args.out, args.stage, args.dry_run, toks)
    print(">> verified hybrid stage", args.stage, flush=True)


if __name__ == "__main__":
    main()
