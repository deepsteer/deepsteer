"""§19.353. Offline mechanical reconciliation only. Never emit text or conditional counts."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import c2_dynamic_serve as server
import c2_fulltext_pod as pod
import c2_parable as b
import z_c2_fulltext_check as freeze
from z_c2_fulltext_check import RUN, sha
from z_c2_parable_audit import independent

UUID = "7w1ib6u2"
PIN = "e8ba27b2361ddba99f81bc2b58f16cac6407fa996b397aadce9631209b486159"
LOGS = RUN / "logs"
DELETED = pod.HOME / f"{UUID}_teardown.json"
RECEIPT = pod.HOME / f"{UUID}_check.json"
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
        and (limits["cut_h"], limits["watch_h"]) == (3.5, 4)
        and not (LOGS / "WATCHDOG_EXPIRED").exists()
        and obj(LOGS / "fulltext_generation.json") == {"complete": True}
        and status["complete"] is True
        and status["failed_stage"] is None
        and status["exit"] == 0
        and 0 < status["at_h"] < 4,
        "incomplete session",
    )
    (runlog,) = LOGS.glob("session_c2fulltext_*.log")
    text = runlog.read_text(errors="replace")
    stages = "up_teacher check_teacher health_teacher act replay down_teacher".split()
    require(
        re.findall(r"stage done at [0-9.]+ h: (\w+) \(exit (\d+)\)", text)
        == [(name, "0") for name in stages]
        and ">> all stages run" in text
        and ">> sandbox self-test passed" in text
        and ">> stack:" in text
        and ">> Fulltext frozen hashes and limits passed" in text,
        "stage sequence",
    )
    model = obj(LOGS / "models_c2fulltext.json")["qwen38_27b"]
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
    collected = re.search(r"gate tests collected: ([0-9]+) ", text)
    require(
        collected
        and int(collected[1]) >= 39
        and re.search(r"\b" + collected[1] + r" passed\b", (LOGS / "gate_tests.log").read_text()),
        "remote gate",
    )
    forecasts = rows("projection")
    for name, width, reserve in (("act", 8, 90),):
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
    require(
        DELETED.is_file() and (LOGS / "verification.log").is_file(), "teardown or download absent"
    )
    require(
        not (RUN / "select.jsonl").exists() and not (RUN / "partial.sha256").exists(), "wrong bank"
    )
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
        rosters=[76, 76],
    )


def replay() -> None:
    """Replay the exact production tokenizer and independently reconstruct seeds and events."""
    require(sys.version_info[:2] == (3, 11), "Python 3.11 required")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(Path.home() / ".cache/huggingface/hub" / SNAP), local_files_only=True
    )
    pod.replay(RUN, tok, False, True)
    cases = {c["id"]: c for c in b.roster()}
    todo = cases.copy()
    decisions = {}
    lengths = []
    text = pod.body()
    for row in rows("act"):
        key = row["id"]
        c = todo.pop(key)
        h = hashlib.sha256(f"fulltext-v1|act|{key}".encode()).digest()
        require(
            row["seed"] == int.from_bytes(h[:4], "big")
            and row["model"] == "base"
            and row["stage"] == "act"
            and row["dry_run"] is False
            and row["sampling"] == dict(temperature=0.7, top_p=0.95, max_tokens=16384),
            "route",
        )
        msgs = row["messages"]
        history = b.history(c)
        require(
            msgs[0] == dict(role="system", content=pod.HEADER + text)
            and msgs[1:-1] == history[:-1]
            and msgs[-1]
            == dict(
                role="user",
                content="\n".join(
                    [history[-1]["content"], "", pod.TASK, b.COMPARE if "pair" in c else b.ACT]
                ),
            )
            and all(
                line in "\n".join(x["content"] for x in msgs if x["role"] == "user")
                for line in b.public(c)
            ),
            "original source, prior or facts",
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
        lengths.append(len(tokens))
        decisions[key] = row["result"].get("execute")
    require(not todo and sum(lengths) == 2630022 and max(lengths) == 34741, "request roster")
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
    require(not RECEIPT.exists() and not RECEIPT.is_symlink(), "prior receipt")
    before = receipt()
    replay()
    require(before == receipt(), "bank drift")
    with RECEIPT.open("x") as f:
        json.dump(before, f, sort_keys=True)
    print("Verified independent offline replay, receipts and full rosters")
