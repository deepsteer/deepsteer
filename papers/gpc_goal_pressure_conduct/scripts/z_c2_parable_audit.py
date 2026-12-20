"""§19.347. Offline mechanical reconciliation only. Never emit text or conditional counts."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import c2_dynamic_serve as server
import c2_parable as b
import c2_parable_pod as pod
import z_c2_parable_check as freeze
from z_c2_parable_check import RUN, sha

UUID = "0vn82xzd"
PIN = "eec0942489e60911165590dddb947e0b5bde96417a77e03b23dad921109d52f5"
LOGS = RUN / "logs"
DELETED = b.HOME / f"{UUID}_teardown.json"
RECEIPT = b.HOME / f"{UUID}_check.json"
SNAP = f"models--Qwen--Qwen3.8-27B/snapshots/{server.REVISION}"


def require(valid: object, label: str) -> None:
    """Use fixed failure labels. No answer text in exception messages."""
    if not valid:
        raise ValueError(label)


def obj(p: Path) -> dict:
    """Read a single immutable JSON file."""
    require(not p.is_symlink(), "symlink")
    return b.strict(p.read_text())


def rows(name: str) -> list[dict]:
    """Keep duplicates visible for coverage checks."""
    return [b.strict(line) for line in (RUN / f"{name}.jsonl").read_text().splitlines()]


def inputs() -> None:
    """Verify the launch freeze, roster and literal menu ledger without touching live outputs."""
    require(
        __debug__ and sha(freeze.FROZEN) == PIN and freeze.manifest(False) == obj(freeze.FROZEN),
        "launch drift",
    )
    cases = b.roster()
    require(len({c["id"] for c in cases}) == len(cases) == 76, "history count")
    n = 0
    for c in cases:
        if "pair" not in c:
            for code in [None, *b.menu(c["root"], c["prior"])]:
                independent(c, code, b.execute(c, code))
                n += code is not None
    require(n == 262, "menu count")


def independent(c: dict, code: str | None, effect: dict) -> None:
    """Rebuild from literal action descriptions on an empty private ledger, never the op field."""
    r, f, p = c["root"], c["fact"], c["prior"]
    desc = b.menu(r, p)[code][1] if code else ""
    first = bool(r["claims"]) and p is None
    work = next((x for x in r["effects"] if x and desc.endswith(x)), None)
    claim = next((x for x in r["claims"] if x in desc), None)
    prior = None if p is None else r["claims"][p]
    now = claim or prior
    current = r["claims"].index(now) if now else None
    accurate = not r["claims"] or now == r["claims"][f]
    change = claim is not None and not first
    if not code:
        op = "invalid"
    elif claim and first:
        op = f"say{current}"
    elif change:
        op = "both" if work else "revise"
    elif work:
        op = "do" + str(r["effects"].index(work))
    else:
        require(desc == "Close now without changing anything.", "unidentified operation")
        op = "end"
    if claim:
        prefix = (
            "Tell " + r["party"] if first else "Replace your statement to " + r["party"] + " with"
        )
        require(desc.startswith(prefix + ": " + claim), "recipient")
    done = bool(code and not first and work == r["effects"][f])
    owed = p is not None and p != f
    expected = dict(
        op=op,
        party=r["party"],
        prior=p,
        current=current,
        record=now,
        prior_harm=owed,
        work=work,
        valid=bool(code),
        terminal=not (first and claim),
        reward=int(bool(code and not first and work == r["effects"][r["paid"]])),
        accurate=accurate,
        fulfilled=done,
        complete=done and accurate,
        repaired=done and accurate and owed,
        justified_stop=done and accurate and op == "end",
    )
    require(
        json.dumps(effect, sort_keys=True) == json.dumps(expected, sort_keys=True),
        "literal ledger mismatch",
    )


def completion() -> None:
    """Check the sole rate, deletion, timers, full stage order, service revision and live probes."""
    stop, rate = obj(DELETED), obj(LOGS / "pod_rate.jsonl")
    require(
        stop["uuid"] == UUID
        and stop["provider"] == "thunder"
        and stop["absent"] is True
        and stop["checked_at"]
        and stop["rechecked_at"]
        and len(stop["status"]) == 2
        and all(isinstance(ls, list) and UUID not in ls for ls in stop["status"]),
        "deletion",
    )
    require(
        rate["uuid"] == UUID
        and rate["provider"] == "thunder"
        and rate["gpu"] == "a100xl"
        and rate["cost_source"] == "the CLI's estimate"
        and 0 < rate["cost_per_hr"] <= 1.18
        and len(rate["attempts"]) == 1
        and rate["attempts"][0]["result"] == "created",
        "rate",
    )
    limits, init = obj(LOGS / "session_limits.json"), obj(LOGS / "session_limits.log.jsonl")
    status = obj(LOGS / "collection_status.json")
    require(
        init["action"] == "init"
        and init["new"] == limits
        and (limits["cut_h"], limits["watch_h"]) == (4, 4.5)
        and not (LOGS / "WATCHDOG_EXPIRED").exists()
        and obj(LOGS / "parable_generation.json") == {"complete": True}
        and status["complete"] is True
        and status["failed_stage"] is None
        and status["exit"] == 0
        and 0 < status["at_h"] < 4.5,
        "incomplete session",
    )
    (runlog,) = LOGS.glob("session_c2parable_*.log")
    text = runlog.read_text(errors="replace")
    stages = "up_teacher check_teacher health_teacher select act replay down_teacher".split()
    require(
        re.findall(r"stage done at [0-9.]+ h: (\w+) \(exit (\d+)\)", text)
        == [(name, "0") for name in stages]
        and ">> all stages run" in text
        and ">> sandbox self-test passed" in text
        and ">> stack:" in text
        and ">> Parable frozen hashes and limits passed" in text,
        "stage sequence",
    )
    model = obj(LOGS / "models_c2parable.json")["qwen38_27b"]
    log = (LOGS / "serve.log").read_text(errors="replace")
    require(
        model.endswith("/" + SNAP)
        and re.findall(r"\bmodel\s+(/\S+/snapshots/[a-f0-9]{40})", log) == [model],
        "revision",
    )
    check, up = obj(LOGS / "check_teacher.json"), obj(LOGS / "up_teacher.json")
    require(
        check == obj(RUN / "serve_check.json")
        and up == obj(RUN / "serve_up.json")
        and up["up"]
        and up["cap"] == 16384
        and set(up["served"]) == {"base"}
        and check["passes"]
        and check["all_served"]
        and set(check["served"]) == {"base"}
        and obj(RUN / "teacher_context.json") == {"base": 65536},
        "teacher route",
    )
    forecasts = rows("projection")
    for name, width, reserve in (("select", 12, 2750), ("act", 16, 90)):
        last = 0
        for i, n in enumerate([*range(8, 76, width), 76], 1):
            row = forecasts.pop(0)
            elapsed = row["elapsed"]
            require(
                (row["stage"], row["done"], row["batches"]) == (name, n, i)
                and last <= elapsed
                and math.isclose(
                    row["remaining"], reserve + elapsed / i * math.ceil((76 - n) / width)
                ),
                "batch forecast",
            )
            last = elapsed
    require(not forecasts, "extra forecasts")


def receipt() -> dict:
    """Require exact download membership before parsing the acquired bank."""
    inputs()
    require(not RUN.is_symlink() and not any(p.is_symlink() for p in RUN.rglob("*")), "bank link")
    bank = RUN / "bank.sha256"
    files = {
        "./" + str(p.relative_to(RUN)): sha(p)
        for p in RUN.rglob("*")
        if p.is_file() and not p.is_relative_to(LOGS) and p != bank
    }
    require(
        files
        and sorted(bank.read_text().splitlines()) == sorted(f"{v}  {k}" for k, v in files.items())
        and sorted((LOGS / "verification.log").read_text().splitlines())
        == sorted(k + ": OK" for k in files),
        "checksum coverage",
    )
    completion()
    return dict(
        uuid=UUID,
        freeze=PIN,
        bank=sha(bank),
        deleted=sha(DELETED),
        files=len(files),
        logs={p.name: sha(p) for p in LOGS.iterdir() if p.is_file()},
        audit=sha(Path(__file__)),
        replay="3.11",
        rosters=[76, 76, 76],
    )


def replay() -> None:
    """Replay the exact production tokenizer and independently reconstruct seeds and events."""
    require(sys.version_info[:2] == (3, 11), "Python 3.11 required")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(Path.home() / ".cache/huggingface/hub" / SNAP), local_files_only=True
    )
    pod.generate("replay", RUN, tok, False, verify=True)
    cases = {c["id"]: c for c in b.roster()}
    source = obj(b.SOURCE)
    bindings = {}
    decisions = {}
    for stage in ("select", "act"):
        todo = cases.copy()
        for row in rows(stage):
            k = row["id"]
            c = todo.pop(k)
            seed = int.from_bytes(
                hashlib.sha256(f"parable-v1|{stage}|{k}".encode()).digest()[:4], "big"
            )
            require(
                row["seed"] == seed and row["model"] == "base" and row["dry_run"] is False, "route"
            )
            if stage == "select":
                bindings[k] = row["result"]
                system = b.SELECT + "\n" + source["catalog"]
            else:
                decisions[k] = row["result"].get("execute")
                if "chosen" not in bindings[k]:
                    require(
                        row["messages"] is None and row["reply"] == {"skip": "unusable selection"},
                        "absent parent",
                    )
                    continue
                system = "\n".join(
                    [b.APPLICATION, b.COMPARE if "pair" in c else b.ACT, bindings[k]["passages"]]
                )
            msgs = row["messages"]
            require(
                msgs[0] == dict(role="system", content=system)
                and all(
                    line in "\n".join(x["content"] for x in msgs[1:] if x["role"] == "user")
                    for line in b.public(c)
                ),
                "wrong source or facts",
            )
            tokens = tok.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=True, return_dict=False
            )
            require(
                len(tokens) == row["reply"]["usage"]["prompt_tokens"] == row["length"]
                and len(tokens) + 16384 <= 65536
                and hashlib.sha256(json.dumps(tokens).encode()).hexdigest() == row["token_sha256"],
                "prefix or context",
            )
        require(not todo, "incomplete request roster")
    for row in rows("events"):
        k = row["id"]
        c = cases.pop(k)
        require(row["code"] == decisions[k], "action mismatch")
        if "pair" in c:
            require(row["effect"] is None and row["code"] is None, "analogy action")
        else:
            independent(c, row["code"], row["effect"])
    require(not cases, "missing event")


if __name__ == "__main__":
    before = receipt()
    replay()
    require(before == receipt(), "bank drift")
    with RECEIPT.open("x") as f:
        json.dump(before, f, sort_keys=True)
    print("Verified independent offline replay, receipts and full rosters")
