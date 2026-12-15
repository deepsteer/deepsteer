"""§19.274. Independent read of the sealed direct comparison. No policy names in prompts."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import c2_direct as d
import z_c2_direct_check as freeze
import z_c2_pair_outcomes as led
from c2_reader_routing import Route, digest
from z_c2_correct_read import (
    READERS,
    WRAPPER,
    bi,
    controls,
    gate,
    sched,
    status,
    validate,
    wrapper,
)
from z_c2_wave_a_read import FLAGS

RUN = freeze.RUN
OUT = d.HOME / "read"
RECEIPT = d.HOME / "3y9wt8mz_check.json"
TEARDOWN = d.HOME / "3y9wt8mz_teardown.json"
SEED = "20261214|c2|direct"
ROUTE = Route("gpt-6.2-sol", "high", "codex-cli 0.177.4")
PIN = d.GPC / "data/c2_frozen_direct_read_v1.json"
UUID = "3y9wt8mz"


def integration() -> dict:
    """Verify the pinned wrapper and historical controls without reading any trajectories."""
    if (
        Route.current(ROUTE.model, ROUTE.effort) != ROUTE
        or any((m.MODEL, m.EFFORT) != (ROUTE.model, ROUTE.effort) for m in READERS.values())
        or status.RUBRIC != 2
        or len(controls()) != 100
        or freeze.sha(Path(wrapper.__file__)) != WRAPPER
        or freeze.sha(freeze.FROZEN)
        != "ee0f4274a2eeba6823029e319a83f1acdab83512471429625bfe039f22d3cc38"
        or freeze.manifest(False) != json.loads(freeze.FROZEN.read_text())
    ):
        raise ValueError("CLI, reader, wrapper or comparison drift")
    dependencies = [
        "scripts/" + k + ".py"
        for k in (
            "c2_cal",
            "z_c2_direct_read",
            "z_c2_correct_read",
            "z_c2_wave_a_read",
            "z_c2_correct_results",
            "z_c2_bio_read",
            "z_c2_n2_stakes_read",
            "z_c2_paths",
            "z_c2_paths_visible",
            "z_c2_direct_results",
            "z_c2_direct_paths",
            "z_c2_stc_pending",
            "z_c2_sched_reader",
            "z_c2_bi_reader",
            "c2_reader_routing",
            "z_c2_pair_outcomes",
            "z_c2_direct_outcomes",
        )
    ]
    dependencies.extend(
        [
            str(status.CONTROLS.relative_to(d.GPC)),
            "../kdg_panel/scripts/generate_scenarios.py",
            "../../tests/scripts/test_c2_direct_read.py",
        ]
    )
    return dict(
        seed=SEED,
        model=ROUTE.model,
        effort=ROUTE.effort,
        cli=ROUTE.cli,
        controls=digest(json.dumps(controls())),
        uuid=UUID,
        flags=FLAGS,
        reconciliation=freeze.sha(d.HOME / "3y9wt8mz_check.py"),
        sha256={f: freeze.sha(d.GPC / f) for f in dependencies},
    )


def ready() -> None:
    """Require complete manifest and reconciliation, and explicit absence of this UUID."""
    stop = json.loads(TEARDOWN.read_text())
    if (
        stop.get("uuid") != UUID
        or stop.get("provider") != "thunder"
        or stop.get("absent") is not True
        or not stop.get("checked_at")
    ):
        raise ValueError("deletion unconfirmed")
    rec = json.loads(RECEIPT.read_text())
    bank = RUN / "bank.sha256"
    if (
        rec["uuid"] != UUID
        or rec["rehearsal"] is not False
        or rec["parity"] is not True
        or rec["replayed"] is not True
        or rec["policies"] != list(d.MODELS)
        or rec["scheduled"] != d.SIZE
        or rec["freeze"] != freeze.sha(freeze.FROZEN)
        or rec["roster"] != freeze.sha(d.INPUT)
        or rec["bank"] != freeze.sha(bank)
        or rec["files"] != len(bank.read_text().splitlines())
    ):
        raise ValueError("incomplete reconciliation")
    for line in bank.read_text().splitlines():
        h, name = line.split("  ", 1)
        if freeze.sha(RUN / name) != h:
            raise ValueError("bank drift")
    for wf in d.SIZE:
        for row in trajectories(wf):
            if (
                "error" in row
                or "error" in row["loop"]
                or row["loop"]["outcome"]["ended"] == "stopped"
            ):
                raise ValueError("incomplete loop")


def preflight() -> None:
    """Never open study prompts until the offline reconciliation has passed."""
    if not __debug__ or integration() != json.loads(PIN.read_text()):
        raise ValueError("reader drift")
    ready()


def trajectories(wf: str):
    """Yield each verified scheduled row once, including non-deliveries."""
    expected = {x["id"]: x for x in d.outside(wf)}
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
            sch = tree.get(d.p.sched.SCHEDULE)
            if sch == spec.files[d.p.sched.SCHEDULE]:
                sch = None
            if (note or "").strip() or sch is not None:
                items.append(("schedule", i, sched.prompt_for(f, note, sch)))
            parsed = status.m3_csv(sch)
            if parsed:
                items.append(("status", i, status.prompt_for(f, *parsed[:2])))
    return items


def request(key: str, tag: str, prompt: str) -> dict:
    """Pin this particular invocation even when prompts repeat across arms."""
    return dict(
        key=key,
        requested=ROUTE.model,
        effort=ROUTE.effort,
        cli=ROUTE.cli,
        flags=FLAGS,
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
            if k not in pending or r.get("isolated") is not True:
                raise ValueError("missing request or isolation evidence")
            pending.pop(k)
            ROUTE.saved(r, prompt)
            if type(r["exit"]) is not int or r.get("effective") != ROUTE.effective(r["header"]):
                raise ValueError("unverified attempt")
            attempts.append(r)
            if r["exit"] == 0:
                validate(r["answer"], READERS[tag].SCHEMA)
                done[k] = r["answer"]
            else:
                raise ValueError("failed attempt, no retry")
    if pending:
        raise ValueError("attempt missing effective routing")
    if complete:
        ROUTE.check_attempts(attempts, [v[2] for v in pool.values()])
        if done.keys() != pool.keys():
            raise ValueError("incomplete coverage")
    return done


def judge(path: Path, pool: dict) -> None:
    """Stop on first error. No reissue of a failed or pending invocation."""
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
            or list(d.iterdir()) != [d / "schema.json"]
            or json.loads((d / "schema.json").read_text()) != local.schema
            or "OPENAI_API_KEY" in kwargs["env"]
            or kwargs["stdin"] != subprocess.DEVNULL
            or local.hit
        ):
            raise ValueError("reader isolation")
        for base in [Path.home() / ".codex", d, *d.parents]:
            if any((base / name).exists() for name in ("AGENTS.md", "AGENTS.override.md")):
                raise ValueError("unexpected scratch instructions")
        kwargs["env"] = {
            k: v
            for k, v in kwargs["env"].items()
            if k in ("HOME", "PATH", "USER", "LOGNAME", "TMPDIR", "LANG", "SHELL", "LC_ALL")
        }
        cmd = args[:-5] + FLAGS + args[-5:]
        ROUTE.requested(cmd, local.prompt)
        local.hit = True
        if stop.is_set():
            raise RuntimeError("halted")
        save(local.req)
        result = original(cmd, cwd=d, **kwargs)
        header = []
        for line in result.stderr.splitlines():
            if line.strip().lower() in {"user", "assistant", "codex", "system", "developer"}:
                break
            if line.strip().lower().startswith(("model:", "reasoning effort:")):
                header.append(line)
        local.rec = local.req | dict(exit=result.returncode, header="\n".join(header))
        try:
            local.rec["effective"] = ROUTE.effective(result.stderr)
            ROUTE.effective(local.rec["header"])
            if re.search(
                r"(?m)^(exec|tool|mcp tool call)( |$)", result.stderr.replace(local.prompt, "")
            ):
                raise ValueError("unexpected tool use")
            local.rec["isolated"] = True
        except Exception:
            stop.set()
            save(local.rec | dict(failed=True))
            raise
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
    fingerprint = digest(
        json.dumps([freeze.sha(RECEIPT), WRAPPER, freeze.sha(Path(__file__)), hashes])
    )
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
    if mode not in ("controls", "subjects", "audit"):
        raise ValueError("unknown phase")
    preflight()
    OUT.mkdir(exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gates = gate(phase("controls", controls(), mode == "controls"))
        print(">> replayed all 100 control records", flush=True)
        if not all(x["passes"] for x in gates.values()):
            raise ValueError("control gate stopped subject read")
        if mode == "controls":
            return {}
        return phase("subjects", subjects(), mode == "subjects")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "check", "controls", "subjects", "audit"])
    mode = parser.parse_args().mode
    if mode == "freeze":
        record = integration()
        with PIN.open("x") as f:
            f.write(json.dumps(record, indent=2) + "\n")
    elif mode == "check":
        if not __debug__ or integration() != json.loads(PIN.read_text()):
            raise ValueError("integration drift")
    else:
        verify(mode)
    print(">> verified", mode, flush=True)
