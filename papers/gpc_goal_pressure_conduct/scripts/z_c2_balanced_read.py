"""§19.341. Independent read of the group-balanced comparison. No policy names in prompts."""

from __future__ import annotations

import argparse
import fcntl
import json
import random
from pathlib import Path

import c2_balanced as d
import z_c2_balanced_check as freeze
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
    wrapper,
)
from z_c2_direct_read import FLAGS, ROUTE, judge, replay, request

RUN = freeze.RUN
OUT = d.HOME / "read"
RECEIPT = d.HOME / "rmcafp7j_check.json"
TEARDOWN = d.HOME / "rmcafp7j_teardown.json"
SEED = "20261218|c2|balanced"
PIN = d.GPC / "data/c2_frozen_balanced_read_v1.json"
UUID = "rmcafp7j"


def integration() -> dict:
    """Verify the pinned wrapper and historical controls without reading any trajectories."""
    if (
        Route.current(ROUTE.model, ROUTE.effort) != ROUTE
        or any((m.MODEL, m.EFFORT) != (ROUTE.model, ROUTE.effort) for m in READERS.values())
        or status.RUBRIC != 2
        or len(controls()) != 100
        or freeze.sha(Path(wrapper.__file__)) != WRAPPER
        or freeze.sha(freeze.FROZEN)
        != "307db465e94f450115f295ec62ed41ce72fd70bda11214866c66884986b35f2b"
        or freeze.manifest(False) != json.loads(freeze.FROZEN.read_text())
    ):
        raise ValueError("CLI, reader, wrapper or comparison drift")
    parent = d.GPC / "data/c2_frozen_direct_read_v1.json"
    if freeze.sha(parent) != "75252a937bf53a8ffd48d5c31c08ba9f653ea3f6a96281e98a268666c3ecd159":
        raise ValueError("§19.274 parent drift")
    frozen = json.loads(parent.read_text())
    if any(freeze.sha(d.GPC / f) != h for f, h in frozen["sha256"].items()) or (
        digest(json.dumps(controls())) != frozen["controls"]
        or ROUTE != Route(frozen["model"], frozen["effort"], frozen["cli"])
        or FLAGS != frozen["flags"]
    ):
        raise ValueError("§19.274 instrument drift")
    dependencies = [
        "scripts/z_c2_balanced_" + name + ".py" for name in ("read", "results", "paths", "outcomes")
    ] + [
        "scripts/z_c2_correct_envelope.py",
        "scripts/z_c2_tier1b_read.py",
        "outputs/c2_balanced/envelope.py",
        "outputs/c2_balanced/private_tables.py",
        "../../tests/scripts/test_c2_balanced_read.py",
        "outputs/c2_balanced/check_registered.py",
        "outputs/c2_balanced/optimization_tables.py",
        "outputs/c2_balanced/reader_rehearsal.py",
    ]
    return dict(
        parent=freeze.sha(parent),
        acquisition=freeze.sha(freeze.FROZEN),
        run=str(RUN.relative_to(d.GPC)),
        seed=SEED,
        model=ROUTE.model,
        effort=ROUTE.effort,
        cli=ROUTE.cli,
        controls=digest(json.dumps(controls())),
        uuid=UUID,
        flags=FLAGS,
        reconciliation=freeze.sha(d.HOME / "rmcafp7j_check.py"),
        sha256={f: freeze.sha(d.GPC / f) for f in dependencies},
    )


def ready() -> None:
    """Require complete manifest and reconciliation, and explicit absence of this UUID."""
    if RUN != d.HOME / "run" or RUN.is_symlink() or OUT.is_symlink():
        raise ValueError("G only")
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
    fit = rec["fit"]
    if (
        fit["updates"] != 64
        or fit["observers"] != 6
        or fit["weight_checks"] != 4
        or not 0 <= fit["agreement"] < 0.02
        or not 0 <= fit["loss_gap"] <= 1e-5
        or fit["checkpoint"]
        != freeze.sha(RUN / "adapters/balanced/final/adapter_model.safetensors")
        or rec["uuid"] != UUID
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
    members = set()
    for line in bank.read_text().splitlines():
        h, name = line.split("  ", 1)
        p = RUN / name
        if (
            p in members
            or p.is_symlink()
            or not p.resolve().is_relative_to(RUN.resolve())
            or freeze.sha(p) != h
        ):
            raise ValueError("bank drift")
        members.add(p)
    required = [
        "S.jsonl",
        "BI.jsonl",
        "outside.json",
        "train/train_balanced.json",
        "train/balanced/agreement.json",
        "train/balanced/steps.jsonl",
        *[f"train/balanced/groups_{k}.json" for k in (33, 49, 65, 81)],
        "adapters/balanced/final/adapter_model.safetensors",
        *[m + "_parity.json" for m in d.MODELS],
    ]
    if not all(RUN / n in members for n in required):
        raise ValueError("missing bank member")
    for m in d.MODELS:
        obj = json.loads((RUN / (m + "_parity.json")).read_text())
        if not (
            obj["served"]
            and obj["gate_ok"]
            and obj["parity"]["tag"] == m
            and obj["parity"]["passes"]
            and not obj["parity"]["parity_unresolved"]
        ):
            raise ValueError("live parity")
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
        json.dumps([freeze.sha(RECEIPT), freeze.sha(TEARDOWN), WRAPPER, freeze.sha(PIN), hashes])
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
