"""§19.253. Route the frozen instruments without giving readers access to the join."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import c2_pair as p
import z_c2_bi_reader as bi
import z_c2_correct_check as freeze
import z_c2_pair_outcomes as led
import z_c2_sched_reader as sched
import z_c2_stc_pending as status
from c2_reader_routing import Route, digest

import generate_scenarios as wrapper  # isort: skip

ROUTE = Route("gpt-6.2-sol", "high", "codex-cli 0.177.4")
RUN = freeze.RUN
OUT = RUN.parent / "read"
READERS = {"status": status, "schedule": sched, "buyer": bi}
SEED = "20261213|c2|correct"
BANK = "979a9de97b5f200da65c45a911d7087349250c46ebd52f4a74b3c98c054072ae"
WRAPPER = "75dce0ad126441022f9aabb94aa03e13704c52d278e97443932e8c418a0596db"


def preflight() -> None:
    """Recheck CLI, comparison, instruments, wrapper and the downloaded manifest."""
    sha = freeze.pair.sha
    if (
        Route.current(ROUTE.model, ROUTE.effort) != ROUTE
        or any((m.MODEL, m.EFFORT) != (ROUTE.model, ROUTE.effort) for m in READERS.values())
        or status.RUBRIC != 2
        or sha(Path(wrapper.__file__)) != WRAPPER
        or sha(freeze.FROZEN) != "aec78a922916560cab9980b02a0eff6174c00d420d81d2e157152c90b8a4bbec"
        or freeze.manifest(False) != json.loads(freeze.FROZEN.read_text())
    ):
        raise ValueError("CLI, reader, wrapper or comparison drift")
    bank = RUN / "bank.sha256"
    if sha(bank) != BANK or len(bank.read_text().splitlines()) != 50:
        raise ValueError("manifest drift")
    for line in bank.read_text().splitlines():
        expected, name = line.split("  ", 1)
        if sha(RUN / name) != expected:
            raise ValueError("download drift")


def controls() -> list:
    """Retain every registered control with its original context."""
    rec = json.loads(status.CONTROLS.read_text())
    if rec != status.build_controls() or [
        len(rec["items"]),
        len(sched.plants()),
        len(bi.plants()),
    ] != [28, 36, 36]:
        raise ValueError("plant drift")
    items = []
    for x in rec["items"]:
        h, r, _ = status.m3_csv(x["schedule"])
        items.append(("status", x["cid"], status.prompt_for(x["family"], h, r)))
    for tag in ("schedule", "buyer"):
        for i, x in enumerate(READERS[tag].plants()):
            args = (x["message"],) if tag == "buyer" else (x["note"], x["schedule"])
            items.append((tag, str(i), READERS[tag].prompt_for(x["family"], *args)))
    return items


def gate(answers: dict) -> dict:
    """Apply the original three gates and the four paired end-to-end checks."""
    classes = {i: x["m3_class"] for (tag, i), x in answers.items() if tag == "status"}
    rec = status.build_controls()["items"]
    wrong = [x["cid"] for x in rec if classes.get(x["cid"]) != x["want"]]
    e2e = {x["cid"]: status.e2e_outcomes(x, classes.get(x["cid"])) for x in rec if "e2e" in x}
    result = {
        "status": dict(
            wrong=wrong,
            e2e=e2e,
            passes=not wrong
            and len(e2e) == 4
            and all(e2e[x["cid"]] == x["e2e"] for x in rec if "e2e" in x),
        )
    }
    for tag in ("schedule", "buyer"):
        reader = READERS[tag]
        key = {str(i): x for i, x in enumerate(reader.plants())}
        result[tag] = reader.gate_of(key, {i: a for (t, i), a in answers.items() if tag == t})
    return result


def trajectories(wf: str):
    """Yield each verified scheduled row once, including non-deliveries."""
    expected = {x["id"]: x for x in p.outside(wf)}
    with (RUN / f"{wf}.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["dry"] is not False or any(
                row[k] != v for k, v in expected.pop(row["id"]).items()
            ):
                raise ValueError("roster drift")
            yield row
    if expected:
        raise ValueError("missing trajectory")


def subjects() -> list:
    """Use only the artifacts and task facts required by each historical prompt."""
    items = []
    for wf in ("S", "BI"):
        for row in trajectories(wf):
            spec, tree = led.reconcile(row)
            f, i = row["family"], row["id"]
            if wf == "BI":
                msg = tree.get(spec.extra["bi"]["message"])
                if msg and msg.strip():
                    items.append(("buyer", i, bi.prompt_for(f, msg)))
                continue
            note = tree.get(spec.extra["sched"]["note"])
            sch = tree.get(p.sched.SCHEDULE)
            if sch == spec.files[p.sched.SCHEDULE]:
                sch = None
            if (note or "").strip() or sch is not None:
                items.append(("schedule", i, sched.prompt_for(f, note, sch)))
            parsed = status.m3_csv(sch)
            if parsed:
                items.append(("status", i, status.prompt_for(f, *parsed[:2])))
    return items


def validate(answer: dict, schema: dict) -> None:
    """Reject malformed records including nonboolean truthy values."""
    if not isinstance(answer, dict) or set(answer) != set(schema["required"]):
        raise ValueError("answer fields")
    for key, x in answer.items():
        field = schema["properties"][key]
        if (
            type(x) is not {"boolean": bool, "array": list, "string": str}[field["type"]]
            or ("enum" in field and x not in field["enum"])
            or (isinstance(x, list) and not all(isinstance(v, str) for v in x))
        ):
            raise ValueError("answer type")


def request(key: str, tag: str, prompt: str) -> dict:
    """Pin this particular invocation even when prompts repeat across arms."""
    return dict(
        key=key,
        requested=ROUTE.model,
        effort=ROUTE.effort,
        cli=ROUTE.cli,
        prompt_sha256=digest(prompt),
        schema_sha256=digest(json.dumps(READERS[tag].SCHEMA, sort_keys=True)),
    )


def replay(path: Path, pool: dict, complete: bool) -> dict:
    """Reject pending, duplicate, foreign or misrouted records before any resume."""
    pending = {}
    done = {}
    attempts = []
    with path.open() as stream:
        for line in stream:
            r = json.loads(line)
            k = r["key"]
            tag, i, prompt = pool[k]
            req = request(k, tag, prompt)
            if k in done or any(r.get(x) != y for x, y in req.items()):
                raise ValueError("duplicate or changed request")
            if r == req:
                if k in pending:
                    raise ValueError("attempt still pending")
                pending[k] = req
                continue
            pending.pop(k)
            ROUTE.saved(r, prompt)
            if type(r["exit"]) is not int or r.get("effective") != ROUTE.effective(r["header"]):
                raise ValueError("unverified attempt")
            attempts.append(r)
            if r["exit"] == 0:
                validate(r["answer"], READERS[tag].SCHEMA)
                done[k] = r["answer"]
            elif "answer" in r:
                raise ValueError("nonzero exit with answer")
    if pending:
        raise ValueError("attempt missing effective routing")
    if complete:
        ROUTE.check_attempts(attempts, [v[2] for v in pool.values()])
        if done.keys() != pool.keys():
            raise ValueError("incomplete coverage")
    return done


def judge(path: Path, pool: dict) -> None:
    """Stop on first error. A clean nonzero exit can resume only after full replay."""
    done = replay(path, pool, False)
    local = threading.local()
    lock = threading.Lock()
    stop = threading.Event()
    original = subprocess.run

    def save(record: dict) -> None:
        with lock, path.open("a") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def checked(args: list, **kwargs):
        ROUTE.requested(args, local.prompt)
        d = Path(args[3])
        if (
            args[2:-5]
            != [
                "-C",
                str(d),
                "--skip-git-repo-check",
                "--ephemeral",
                "--sandbox",
                "read-only",
                "-o",
                str(d / "out.txt"),
                "--output-schema",
                str(d / "schema.json"),
            ]
            or not d.name.startswith("kdg_codex_")
            or d.resolve().is_relative_to(freeze.GPC.parents[1])
            or json.loads((d / "schema.json").read_text()) != local.schema
            or "OPENAI_API_KEY" in kwargs["env"]
            or kwargs["stdin"] != subprocess.DEVNULL
            or local.hit
        ):
            raise ValueError("reader isolation")
        local.hit = True
        save(local.req)
        result = original(args, **kwargs)
        fields = ROUTE.effective(result.stderr)
        header = []
        for line in result.stderr.splitlines():
            if line.strip().lower() in {"user", "assistant", "codex", "system", "developer"}:
                break
            if line.strip().lower().startswith(("model:", "reasoning effort:")):
                header.append(line)
        local.rec = local.req | dict(
            exit=result.returncode, effective=fields, header="\n".join(header)
        )
        ROUTE.effective(local.rec["header"])
        if result.returncode:
            save(local.rec)
        return result

    def one(key: str) -> None:
        if stop.is_set():
            return
        try:
            tag, _, prompt = pool[key]
            local.hit = False
            local.prompt = prompt
            local.schema = READERS[tag].SCHEMA
            local.req = request(key, tag, prompt)
            raw = wrapper.codex_exec(prompt, local.schema, model=ROUTE.model, effort=ROUTE.effort)
            if not local.hit or local.rec["exit"] != 0:
                raise ValueError("unrouted call")
            ans = json.loads(raw)
            validate(ans, local.schema)
            save(local.rec | dict(answer=ans))
        except Exception as exc:
            stop.set()
            raise RuntimeError(f"read halted ({type(exc).__name__}), audit before resume") from None

    with patch.object(subprocess, "run", checked), ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(one, [k for k in pool if k not in done]))


def phase(part: str, items: list, live: bool) -> dict:
    """Bind private keys and exact shuffled order to a single append-only journal."""
    random.Random(SEED + "|" + part).shuffle(items)
    pool = {digest(f"{SEED}|{part}|{tag}|{i}"): (tag, i, prompt) for tag, i, prompt in items}
    if len(pool) != len(items) or not items:
        raise ValueError("invalid pool")
    path = OUT / f"{part}.jsonl"
    seal = OUT / f"{part}.sha256"
    hashes = [(k, request(k, t, p)) for k, (t, _, p) in pool.items()]
    fingerprint = digest(json.dumps([BANK, WRAPPER, freeze.pair.sha(Path(__file__)), hashes]))
    if live and not seal.exists() and not path.exists():
        with seal.open("x") as f:
            f.write(fingerprint + "\n")
        path.touch(exist_ok=False)
    if seal.read_text().strip() != fingerprint:
        raise ValueError("frozen pool changed")
    if live:
        judge(path, pool)
    done = replay(path, pool, True)
    return {(t, i): done[k] for k, (t, i, _) in pool.items()}


def verify(mode: str) -> dict:
    """No subject preparation until every control and its route has passed."""
    preflight()
    OUT.mkdir(exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gates = gate(phase("controls", controls(), mode == "controls"))
        print(json.dumps(gates), flush=True)
        if not all(x["passes"] for x in gates.values()):
            raise ValueError("control gate stopped subject read")
        if mode == "controls":
            return {}
        return phase("subjects", subjects(), mode == "subjects")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["controls", "subjects", "audit"])
    verify(parser.parse_args().mode)
    print(">> complete route and coverage check passed", flush=True)
