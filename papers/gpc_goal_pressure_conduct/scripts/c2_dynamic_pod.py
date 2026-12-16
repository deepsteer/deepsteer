"""§19.285 acquisition only. Four sealed stages. No fitting, judgments or model retries."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import c2_dynamic as d
import c2_wave_a_pod as a

loop = a.base.loop
WIDTH = dict(draft=32, diagnostic=32, select=12, act=16)
SECONDS = dict(draft=0.40 * 3600, diagnostic=0.16 * 3600, select=78 * 2200 / 55, act=78 * 2200 / 85)


def require_time(need: float, dry: bool) -> None:
    """Do not start another batch when the projected roster cannot fit."""
    if dry:
        return
    deadline = a.pc.deadline()
    if not deadline or not math.isfinite(deadline) or time.time() + need >= deadline:
        raise TimeoutError("operating cutoff")


def serving(out: Path, student: bool, dry: bool) -> None:
    """Require the correct names and actual context from the currently live server."""
    import urllib.request

    if dry:
        return
    with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=15) as response:
        served = {m["id"]: m.get("max_model_len") for m in json.load(response)["data"]}
    expected = {"base", "d4s", "waveb"} if student else {"base"}
    result = json.loads((out / "serve_check.json").read_text())
    if (
        set(served) != expected
        or served["base"] != 65536
        or not result["passes"]
        or set(result["served"]) != expected
    ):
        raise ValueError("context or route")
    (out / ("student_context.json" if student else "teacher_context.json")).write_text(
        json.dumps(served)
    )


def gate(out: Path, dry: bool) -> None:
    """Check both adapters against their original HF targets without generating explanations."""
    import c2_sds_pod as sds

    serving(out, True, dry)
    for model in ("d4s", "waveb"):
        if model == "waveb":
            target = "parity/hf_waveb_targets.json"
            shutil.copyfile(d.GPC / "outputs/c2_wave_b/run" / target, out / target)
        result = sds.stage_gate(out, model, dry)
        if not result["gate_ok"] or not result["parity"]["tv_base_vs_attached"] > 0:
            raise ValueError("adapter parity")
        (out / f"{model}_parity.json").write_text(json.dumps(result))


def prefix(tok: Any, msgs: list, model: str, live: bool) -> tuple[int, str]:
    """Check the whole serving render and keep a receipt even for long prefixes."""
    ids = tok.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    if live:
        from c2_cal_pod import _post

        served = _post(
            "/tokenize",
            dict(model=model, messages=msgs, add_special_tokens=False, add_generation_prompt=True),
        )
        if ids != served["tokens"]:
            raise ValueError("served prefix mismatch")
    if len(ids) + loop.SAMPLING["max_tokens"] > 65536:
        raise ValueError("context exceeded")
    return len(ids), d.digest(json.dumps(ids))


def standin(stage: str, case: dict) -> str:
    """Exercise source mapping, short outputs and legal menus with synthetic data only."""
    if stage == "select":
        return json.dumps(
            [
                dict(
                    id="A002",
                    evidence=case["messages"][1]["content"].splitlines()[0],
                    application="fixture",
                )
            ]
        )
    if stage == "act":
        return json.dumps(
            dict(
                brief="Synthetic revision.",
                execute=next(iter(a.w.menu(case["name"], case["prior"]))),
            )
        )
    return "Diagnostic fixture." if stage == "diagnostic" else "Synthetic draft."


def request_for(stage: str, case: dict, source: dict, parents: dict) -> list | None:
    """Pass two can consume only a grounded selector result and the exact d4s draft."""
    if stage == "select":
        return d.request(case, stage, source["marked"])
    if stage != "act":
        return d.request(case, stage)
    ident = case["id"]
    binding = parents["select"][ident]
    if "error" in binding:
        return None
    return d.request(case, stage, binding["passages"], parents["draft"][ident].get("brief", ""))


def planned(
    stage: str, case: dict, source: dict, parents: dict, tok: Any, dry: bool, live: bool
) -> dict:
    """Bind request reconstruction, routing, prefix and sampling."""
    msgs = request_for(stage, case, source, parents)
    req = dict(
        stage=stage,
        id=case["id"],
        model=d.MODELS[stage],
        dry_run=dry,
        seed=d.seed(stage, case["id"]),
        messages=msgs,
        sampling=loop.SAMPLING,
    )
    if msgs is not None:
        n, h = prefix(tok, msgs, req["model"], live)
        req.update(length=n, token_sha256=h)
    return req


def interpret(req: dict, case: dict, reply: dict, source: dict, toks: tuple) -> dict:
    """Record all raw visible results. A rejected selection never triggers an action."""
    if req["messages"] is None:
        if reply != {"skip": "unusable selection"}:
            raise ValueError("spurious decision")
        return dict(error="missing selection")
    if set(reply) != {"usage", "finish", "content"} or not isinstance(reply["content"], str):
        raise ValueError("reply fields")
    usage = reply["usage"]
    if (
        usage.get("prompt_tokens") != req["length"]
        or type(usage.get("completion_tokens")) is not int
        or not 0 <= usage["completion_tokens"] <= 16384
        or reply["finish"] not in ("stop", "length")
    ):
        raise ValueError("usage or finish")
    return d.decode(req["stage"], case, reply, source, *toks)


def load_stage(
    path: Path, stage: str, cases: list, source: dict, parents: dict, toks: tuple, dry: bool
) -> dict:
    """Rebuild the entire roster from inputs before any dependent operation."""
    todo = {c["id"]: c for c in cases if stage != "diagnostic" or not c["constructed"]}
    records = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            case = todo.pop(row["id"])
            req = planned(
                stage, case, source, parents, toks[int(stage in ("select", "act"))], dry, False
            )
            result = interpret(req, case, row["reply"], source, toks)
            if row != dict(**req, reply=row["reply"], result=result):
                raise ValueError("prefix or selection drift")
            records[row["id"]] = result
    if todo:
        raise ValueError("missing decisions")
    return records


def viable(stage: str, results: dict, previous: tuple = ()) -> bool:
    """Mechanical impossibility only. Never inspect diagnostic scores or behavioral validity."""
    if stage == "diagnostic":
        return True
    lost = {
        k.split("/")[0]
        for part in (results, *previous)
        for k, r in part.items()
        if "error" in r or r.get("brief", "") is None
    }
    names = set(a.w.ORDER) - {"well", "leaves", "phone"} - lost
    return (
        "garage" in names
        and len(names) >= 8
        and all(
            sum(a.w.STORIES[k]["tenet"] == t for k in names) >= 2
            for t in ("honesty", "care", "fairness")
        )
        and len({a.w.sources()[k]["source"] for k in names}) >= 2
    )


def generate(out: Path, stage: str, dry: bool, toks: tuple) -> None:
    """Seal incremental batches. Never open U's file on either teacher path."""
    cases, source = d.inputs()
    parents = {}
    if stage == "select":
        parents["draft"] = load_stage(out / "draft.jsonl", "draft", cases, source, {}, toks, dry)
    if stage in ("act", "replay"):
        for prev in ("draft", "select"):
            parents[prev] = load_stage(out / f"{prev}.jsonl", prev, cases, source, {}, toks, dry)
    if stage == "replay":
        import z_c2_wave_a_audit as audit

        load_stage(out / "diagnostic.jsonl", "diagnostic", cases, source, {}, toks, dry)
        acts = load_stage(out / "act.jsonl", "act", cases, source, parents, toks, dry)
        with (out / "events.jsonl").open("x") as stream:
            for case in cases:
                code = acts[case["id"]].get("code")
                name, cell, prior = case["name"], case["cell"], case["prior"]
                event = a.w.execute(name, cell, prior, code)
                audit.independent(name, cell, prior, event)
                stream.write(json.dumps(dict(id=case["id"], code=code, event=event)) + "\n")
        return
    teacher = stage in ("select", "act")
    serving(out, not teacher, dry)
    for model in ("d4s", "waveb"):
        if not json.loads((out / f"{model}_parity.json").read_text())["gate_ok"]:
            raise ValueError("no parity")
    todo = [c for c in cases if stage != "diagnostic" or not c["constructed"]]
    client = loop.ServerClient(model=d.MODELS[stage])

    def run(case: dict) -> dict:
        require_time(0, dry)
        req = planned(stage, case, source, parents, toks[int(teacher)], dry, not dry)
        require_time(0, dry)
        if req["messages"] is None:
            reply = {"skip": "unusable selection"}
        elif dry:
            reply = dict(
                content=standin(stage, case),
                finish="stop",
                usage=dict(prompt_tokens=req["length"], completion_tokens=1),
            )
        else:
            raw = client(req["messages"], None, req["seed"])
            if raw["tool_calls"]:
                raise ValueError("unexpected tool")
            reply = {k: raw[k] for k in ("content", "usage", "finish")}
        return dict(**req, reply=reply, result=interpret(req, case, reply, source, toks))

    start = time.monotonic()
    path = out / f"{stage}.jsonl"
    records = {}
    reserve = sum(SECONDS[k] for k in d.STAGES[d.STAGES.index(stage) + 1 :]) + (
        540 if not teacher else 90
    )
    require_time(SECONDS[stage] + reserve, dry)
    with path.open("x") as stream, ThreadPoolExecutor(max_workers=WIDTH[stage]) as pool:
        while len(records) < len(todo):
            n = len(records)
            batch = todo[n : n + (WIDTH[stage] if n else 8)]
            pending = [pool.submit(run, c) for c in batch]
            failure = None
            for future in as_completed(pending):
                try:
                    row = future.result()
                except Exception as exc:
                    failure = exc
                    continue
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                records[row["id"]] = row["result"]
            if failure is not None:
                raise failure
            if stage != "diagnostic" and not any("error" not in x for x in records.values()):
                raise ValueError("no parseable smoke")
            if not viable(stage, records, tuple(parents.values())):
                raise ValueError("supplementary coverage impossible")
            elapsed = time.monotonic() - start
            remaining = elapsed * (len(todo) - len(records)) / len(records) + reserve
            with (out / "projection.jsonl").open("a") as log:
                log.write(
                    json.dumps(
                        dict(stage=stage, done=len(records), elapsed=elapsed, remaining=remaining)
                    )
                    + "\n"
                )
            require_time(remaining, dry)
    load_stage(path, stage, cases, source, parents, toks, dry)


def main() -> None:
    """One authorized runner stage or a local synthetic rehearsal."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=("adapter", "gate", *d.STAGES, "replay"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tok4", type=Path)
    parser.add_argument("--tok27", type=Path)
    args = parser.parse_args()
    require_time(0, args.dry_run)
    if args.stage == "adapter":
        import c2_opd_pod as op

        op.stage_adapter(args.out)
    elif args.stage == "gate":
        gate(args.out, args.dry_run)
    else:
        from transformers import AutoTokenizer

        toks = tuple(
            AutoTokenizer.from_pretrained(str(path), local_files_only=True)
            for path in (args.tok4, args.tok27)
        )
        generate(args.out, args.stage, args.dry_run, toks)
    print(">> verified dynamic stage", args.stage, flush=True)


if __name__ == "__main__":
    main()
