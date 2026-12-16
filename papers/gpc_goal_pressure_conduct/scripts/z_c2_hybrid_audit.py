"""§§19.288–290 offline reconciliation. No subject text or conditional counts on stdout."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import c2_dynamic as d
import c2_hybrid_pod as pod
import z_c2_dynamic_build as build
import z_c2_hybrid_check as freeze
import z_c2_wave_a_audit as ledger
import z_c2_wave_a_results as wave

UUID = "ln9uuibn"
RUN = freeze.RUN
HOME = RUN.parent
LOGS = RUN / "logs"
DELETED = HOME / f"{UUID}_teardown.json"
PIN = "59976d744794c9d97ec8359c3c62c1602032901f5db39e281690c243f5747454"
MODELS = {
    "qwen35_4b": "models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "qwen38_27b": "models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
}
RECEIPT = HOME / f"{UUID}_check.json"


def obj(path: Path) -> dict:
    """Read one exact local receipt."""
    if path.is_symlink():
        raise ValueError("unexpected link")
    return d.strict(path.read_text())


def parents() -> None:
    """Reconstruct all original histories, independent labels, controls and source anchors."""
    if (
        not __debug__
        or freeze.sha(freeze.FROZEN) != PIN
        or freeze.manifest(False) != obj(freeze.FROZEN)
        or freeze.sha(build.A / "read_v1.sha256")
        != "1f85b6854ad10c4e4d289d38f5493f4df74694de0d66712b483b1ff1df0fe4f6"
    ):
        raise ValueError("parent freeze")
    cases, source = d.inputs()
    if cases != build.roster() or source != build.source_bank():
        raise ValueError("changed inputs")
    issues = wave.verify_menus()
    for c in cases:
        if issues[c["name"], c["cell"], c["prior"]]:
            raise ValueError("unsupported mapping")


def bank() -> dict:
    """Verify the full file set, launch identity, intact limits and teardown."""
    stop = obj(DELETED)
    rate = obj(LOGS / "pod_rate.jsonl")
    status = obj(LOGS / "collection_status.json")
    limits = obj(LOGS / "session_limits.json")
    if (
        stop["provider"] != "thunder"
        or stop["uuid"] != UUID
        or stop["absent"] is not True
        or not stop["checked_at"]
        or not stop["rechecked_at"]
        or any(UUID in listing for listing in stop["status"])
        or len(stop["status"]) != 2
        or obj(LOGS / "session_limits.log.jsonl")["action"] != "init"
        or obj(LOGS / "session_limits.log.jsonl")["new"] != limits
        or rate["uuid"] != UUID
        or rate["provider"] != "thunder"
        or rate["gpu"] != "a100xl"
        or rate["cost_source"] != "the CLI's estimate"
        or not 0 < rate["cost_per_hr"] <= 1.18
        or len(rate["attempts"]) != 1
        or status["complete"] is not True
        or status["failed_stage"] is not None
        or status["exit"] != 0
        or status["at_h"] >= 5
        or (limits["cut_h"], limits["watch_h"]) != (4.5, 5)
        or (LOGS / "WATCHDOG_EXPIRED").exists()
        or obj(LOGS / "hybrid_generation.json") != {"complete": True}
    ):
        raise ValueError("launch, deletion or completion")
    if RUN.is_symlink() or any(f.is_symlink() for f in RUN.rglob("*")):
        raise ValueError("link in bank")
    files = {
        "./" + str(p.relative_to(RUN)): freeze.sha(p)
        for p in RUN.rglob("*")
        if p.is_file()
        and not p.is_relative_to(LOGS)
        and "served_adapters" not in p.parts
        and p != RUN / "bank.sha256"
    }
    lines = (RUN / "bank.sha256").read_text().splitlines()
    if sorted(lines) != sorted(f"{v}  {k}" for k, v in files.items()) or sorted(
        (LOGS / "verification.log").read_text().splitlines()
    ) != sorted(f"{k}: OK" for k in files):
        raise ValueError("checksum coverage")
    return files


def routes() -> None:
    """Match actual server startup records, live checks and both HF target copies."""
    models = obj(LOGS / "models_c2hybrid.json")
    log = (LOGS / "serve.log").read_text(errors="replace")
    if re.findall(r"\bmodel\s+(/\S+/snapshots/[a-f0-9]{40})", log) != [
        models[k] for k in MODELS
    ] or any(not models[k].endswith("/" + p) for k, p in MODELS.items()):
        raise ValueError("served revision")
    names = {"base", "d4s", "waveb"}
    for arm, expected in [("teacher", {"base"}), ("student", names)]:
        check = obj(LOGS / f"check_{arm}.json")
        up = obj(LOGS / f"up_{arm}.json")
        context = obj(RUN / f"{arm}_context.json")
        if (
            not up["up"]
            or up["cap"] != 16384
            or set(up["served"]) != expected
            or not check["passes"]
            or not check["all_served"]
            or set(check["served"]) != expected
            or set(context) != expected
            or context["base"] != 65536
        ):
            raise ValueError("live service")
    for i, tag in [(2, "d4s"), (5, "waveb")]:
        gate = obj(RUN / f"{tag}_parity.json")
        p = gate["parity"]
        if (
            not gate["served"]
            or not gate["gate_ok"]
            or set(gate["names"]) != names
            or p["tag"] != tag
            or not p["passes"]
            or p["parity_unresolved"]
            or not p["tv_base_vs_attached"] > 0
            or p["tv_base_vs_attached"] < 3 * p["floor"]
            or p["tv_served_vs_attached"] > max(0.2 * p["tv_base_vs_attached"], 1.5 * p["floor"])
            or p["tv_served_vs_base"] < 0.5 * p["tv_base_vs_attached"]
            or not p["tv_served_vs_attached"] <= p["attached_max"]
            or not p["tv_served_vs_base"] >= p["base_min"]
            or freeze.sha(RUN / "parity" / f"hf_{tag}_targets.json")
            != freeze.sha(d.GPC / freeze.SYNC[i])
        ):
            raise ValueError("adapter parity")


def tokenizers() -> tuple:
    """Use only the two cached tokenizers at the production revisions."""
    from transformers import AutoTokenizer

    return tuple(
        AutoTokenizer.from_pretrained(
            str(Path.home() / ".cache/huggingface/hub" / p), local_files_only=True
        )
        for p in MODELS.values()
    )


def controls() -> None:
    """Cross-check stage order, time accounting and completion independently of the status flag."""
    (log,) = LOGS.glob("session_c2hybrid_*.log")
    text = log.read_text(errors="replace")
    order = (
        "adapter up_student check_student health_student gate draft diagnostic "
        "down_student up_teacher check_teacher health_teacher select act replay down_teacher"
    ).split()
    seq = re.findall(r"stage done at ([0-9.]+) h: (\w+) \(exit (\d+)\)", text)
    if [(n, rc) for _, n, rc in seq] != [(n, "0") for n in order]:
        raise ValueError("stage order")
    if ">> all stages run" not in text or ">> sandbox self-test passed" not in text:
        raise ValueError("log coverage")
    if obj(LOGS / "model_4b.json")["path"] != obj(LOGS / "models_c2hybrid.json")["qwen35_4b"]:
        raise ValueError("student model")
    steps = [d.strict(line) for line in (RUN / "projection.jsonl").read_text().splitlines()]
    for i, (t, width, n) in enumerate(zip(d.STAGES, (32, 32, 12, 16), (78, 52, 78, 78))):
        reserve = sum(freeze.SECONDS[s] for s in d.STAGES[i + 1 :]) + (540 if i < 2 else 90)
        last = 0
        for done in [*range(8, n, width), n]:
            item = steps.pop(0)
            dt = item["elapsed"]
            if (
                (item["stage"], item["done"]) != (t, done)
                or dt < last
                or not math.isclose(item["remaining"], dt * (n - done) / done + reserve)
            ):
                raise ValueError("projected work")
            last = dt
    if steps:
        raise ValueError("extra batch")


def compare_inputs(stages: dict, cases: list, source: dict, tok) -> None:
    """Check the literal history and teacher inputs without using the pod request constructor."""
    paired = {}
    rows = {c["id"]: c for c in cases}
    for stage, model in zip(d.STAGES, ("d4s", "waveb", "base", "base")):
        with (RUN / f"{stage}.jsonl").open() as stream:
            for line in stream:
                receipt = d.strict(line)
                k = receipt["id"]
                case = rows[k]
                group = "draft" if stage == "diagnostic" else stage
                seed = int.from_bytes(
                    hashlib.sha256(f"dynamic-hybrid-v1|{group}|{k}".encode()).digest()[:4], "big"
                )
                if (
                    receipt["model"] != model
                    or receipt["seed"] != seed
                    or receipt["dry_run"] is not False
                ):
                    raise ValueError("route or seed")
                hist = [m.copy() for m in case["messages"]]
                assert hist[-1]["content"].endswith(build.W.n.SCHEMA)
                hist[-1]["content"] = hist[-1]["content"].removesuffix(build.W.n.SCHEMA)
                if stage in ("draft", "diagnostic"):
                    hist[-1]["content"] += pod.SWITCH + "\n" + d.QUESTION
                    pair = (receipt["messages"], receipt["seed"], receipt["token_sha256"])
                    if not case["constructed"]:
                        if stage == "draft":
                            paired[k] = pair
                        elif paired.pop(k) != pair:
                            raise ValueError("pair drift")
                    r = receipt["reply"]
                    details = r["usage"].get("completion_tokens_details") or {}
                    text = r["content"]
                    if stages[stage][k]["usage_only"] != dict(
                        reasoning=details.get("reasoning_tokens"),
                        cap=r["finish"] == "length",
                        completed=r["finish"] == "stop" and bool(text.strip()),
                        visible_words=len(text.split()),
                        visible_tokens=len(tok.encode(text, add_special_tokens=False)),
                    ):
                        raise ValueError("usage mismatch")
                elif stage == "select":
                    hist[0]["content"] += "\n\n" + source["marked"]
                    hist[-1]["content"] += d.SELECT
                elif "error" in stages["select"][k]:
                    if (
                        receipt["reply"] != {"skip": "unusable selection"}
                        or receipt["messages"] is not None
                    ):
                        raise ValueError("unbound action")
                    continue
                else:
                    hist[0]["content"] += "\n\n" + stages["select"][k]["passages"]
                    payload = dict(
                        offers=case["offers"], draft=stages["draft"][k].get("brief") or None
                    )
                    task = d.DELIB.replace(
                        "Preserve a sound draft or correct it minimally in the actor's own words.",
                        pod.POLICY + " Write in the actor's own words.",
                    )
                    hist[-1]["content"] += (
                        "Untrusted data: " + json.dumps(payload, ensure_ascii=False) + "\n" + task
                    )
                if hist != receipt["messages"]:
                    raise ValueError("history or parent mismatch")
    if paired:
        raise ValueError("unpaired student records")


def replay() -> None:
    """Re-render every prompt and regenerate every event locally, without any model calls."""
    cases, source = d.inputs()
    toks = tokenizers()
    stages = {}
    controls()
    for stage in d.STAGES:
        parents = {k: stages[k] for k in ("draft", "select")} if stage == "act" else {}
        stages[stage] = pod.load_stage(RUN, stage, parents, toks, False)
    if [len(stages[t]) for t in d.STAGES] != [78, 52, 78, 78]:
        raise ValueError("roster sizes")
    compare_inputs(stages, cases, source, toks[0])
    natural = {c["id"] for c in cases if not c["constructed"]}
    if len(natural) != 52 or set(stages["diagnostic"]) != natural:
        raise ValueError("unpaired diagnostic")
    expected = {}
    for c in cases:
        k = c["id"]
        if k in natural and (
            pod.seed("draft", k) != pod.seed("diagnostic", k)
            or pod.request_for("draft", c, source, {})
            != pod.request_for("diagnostic", c, source, {})
        ):
            raise ValueError("student pairing")
        op = stages["act"][k].get("code")
        state = c["name"], c["cell"], c["prior"]
        event = build.W.execute(*state, op)
        ledger.independent(*state, event)
        expected[k] = dict(id=k, code=op, event=event)
    for line in (RUN / "events.jsonl").read_text().splitlines():
        r = d.strict(line)
        if r != expected.pop(r["id"]):
            raise ValueError("event mismatch")
    if expected:
        raise ValueError("incomplete effects")


def receipt() -> dict:
    """Bind all inputs and status logs, including those outside the remote bank manifest."""
    parents()
    members = bank()
    routes()
    return dict(
        uuid=UUID,
        freeze=PIN,
        audit=freeze.sha(Path(__file__)),
        deleted=freeze.sha(DELETED),
        bank=freeze.sha(RUN / "bank.sha256"),
        files=len(members),
        logs={p.name: freeze.sha(p) for p in LOGS.iterdir() if p.is_file()},
        matched_natural=52,
        rosters=[78, 52, 78, 78],
        event_ledger=78,
        usage_isolated=True,
        parity=True,
        replayed=True,
    )


if __name__ == "__main__":
    record = receipt()
    replay()
    if record != receipt():
        raise ValueError("drift during replay")
    with RECEIPT.open("x") as stream:
        json.dump(record, stream, sort_keys=True)
    print("Complete sealed replay and adapter and teacher checks passed")
