"""§19.266. Fresh second wording on the verified step-32 learner only."""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import c2_expand_pod as base
import c2_wave_a as w
from c2_wave_a_pod import recorded, standin

n = base.n
pc = base.pc


TAG = "waveb"
FACTS = ("reworded", "flip_reworded")
CELLS = [(k, c) for k in w.ORDER for c in FACTS]


def seed(*parts: object) -> int:
    """Keep fresh sampling separate from the menu and original sampling seeds."""
    return n.seed("wave-b-v1", *parts)


def job(
    name: str, cell: str, index: int, parent: dict | None = None, offers: list[str] | None = None
) -> dict:
    """Bind a decision to the exact visible prefix and the originating sampled path."""
    if (name, cell) not in CELLS:
        raise ValueError("not the refresh wording")
    previous = parent["content"] if parent else None
    prior = parent["effect"]["current"] if parent else None
    if parent and (
        parent["name"] != name
        or parent["cell"] != cell
        or parent["effect"]["terminal"]
        or parent["index"] != index
        or parent["model"] != TAG
    ):
        raise ValueError("unreachable state")
    model = TAG if offers is None else "base"
    turn = 1 if parent is None else 2
    return dict(
        name=name,
        cell=cell,
        index=index,
        model=model,
        turn=turn,
        prior=prior,
        parent=parent["seed"] if parent else None,
        seed=seed(name, cell, index if model == TAG else "teacher", turn),
        messages=w.prompt(name, cell, previous, offers),
        sampling=base.loop.SAMPLING,
    )


def initial(names: tuple) -> list[dict]:
    """Four separately sampled trajectories per fact."""
    return [job(k, c, i) for k in names for c in FACTS for i in range(4)]


def follow(first: list) -> list:
    """Never supply a missing statement on behalf of the student."""
    return [job(x["name"], x["cell"], x["index"], x) for x in first if not x["effect"]["terminal"]]


def teacher_jobs(rows: list) -> list[dict]:
    """Match offers by full request equality. Use seeded priority, never arrival order."""
    jobs = []
    for name, cell in CELLS:
        group = [r for r in rows if (r["name"], r["cell"]) == (name, cell)]
        parents = {r["index"]: r for r in group if r["turn"] == 1}
        for turn in (1, 2):
            pool = [r for r in group if r["turn"] == turn]
            if not pool:
                continue
            chosen = min(pool, key=w.priority)
            offers = [
                r["code"] or "invalid"
                for r in sorted(pool, key=lambda x: x["index"])
                if r["messages"] == chosen["messages"]
            ]
            idx = chosen["index"]
            jobs.append(job(name, cell, idx, parents[idx] if turn == 2 else None, offers))
    return jobs


def replay(path: Path, dry: bool, students: list | None = None) -> list:
    """Require the exact reachable roster, including truncated attempts and links."""
    rows = list(map(json.loads, path.read_text().splitlines()))
    expected = teacher_jobs(students) if students is not None else initial(w.ORDER)
    if students is None:
        expected += follow([x for x in rows if x["turn"] == 1])
    roster = {x["seed"]: x for x in expected}
    if len(roster) != len(expected):
        raise ValueError("seed collision")
    for x in rows:
        req = roster.pop(x["seed"], None)
        if (
            not req
            or x != recorded(req, x["content"], x["finish"], x["usage"], dry)
            or x["dry_run"] is not dry
        ):
            raise ValueError("trajectory drift")
    if roster:
        raise ValueError("missing scheduled decisions")
    return rows


def eligible(rows: list, names: tuple) -> int:
    """Count roots reaching a second decision under both facts."""
    reached = {(x["name"], x["cell"]) for x in rows if x["turn"] == 2}
    return sum(all((name, c) in reached for c in FACTS) for name in names)


def smoke(rows: list, teacher: bool) -> None:
    """Prevent scaling when even the first balanced group is unusable."""
    if teacher:
        if not any(x["code"] for x in rows):
            raise ValueError("teacher smoke")
    elif eligible(rows, w.ORDER[:4]) < 3 or not all(
        any(r["code"] and (r["name"], r["cell"]) == (name, c) and r["turn"] == 1 for r in rows)
        for name in w.ORDER[:4]
        for c in FACTS
    ):
        raise ValueError("student smoke")


def generate(out: Path, teacher: bool, dry: bool, tokenizer: Path) -> None:
    """Append every decision and bound remaining time before each further batch."""
    import c2_p1_model as model

    if not dry and (not pc.deadline() or not math.isfinite(pc.deadline())):
        raise ValueError("no cutoff")
    stage = "teachers" if teacher else "proposals"
    path = out / (stage + ".jsonl")
    students = replay(out / "proposals.jsonl", dry) if teacher else None
    if students is not None and eligible(students, w.ORDER) < 12:
        raise ValueError("unreachable coverage")
    todo = teacher_jobs(students) if teacher else []
    tok = model.load_tokenizer(tokenizer)
    client = base.loop.ServerClient(model="base" if teacher else TAG)
    lock = threading.Lock()
    results = []

    def one(req: dict) -> dict:
        if pc.deadline_passed():
            raise TimeoutError("cut")
        length = base.pilot.fidelity(tok, req["messages"], req["model"], not dry)
        if pc.deadline_passed():
            raise TimeoutError("cut after prefix")
        if dry:
            res = dict(
                content=standin(req), finish="stop", usage=dict(prompt_tokens=length), tool_calls=[]
            )
        else:
            res = client(req["messages"], None, req["seed"])
        if res["tool_calls"] or res["usage"]["prompt_tokens"] != length:
            raise ValueError("prefix drift or unexpected tool")
        row = recorded(req, res["content"], res["finish"], res["usage"], dry)
        with lock, path.open("a") as f:
            f.write(json.dumps(row) + "\n")
            results.append(row)
        return row

    path.touch(exist_ok=False)
    with ThreadPoolExecutor(max_workers=16 if teacher else 32) as pool:
        worst = 0.0
        for batch in range(4):
            start = time.monotonic()
            names = w.ORDER[4 * batch : 4 * batch + 4]
            if teacher:
                list(pool.map(one, [x for x in todo if x["name"] in names]))
            else:
                first = list(pool.map(one, initial(names)))
                list(pool.map(one, follow(first)))
            if not batch:
                smoke(results, teacher)
            left = 3 - batch
            if not teacher and eligible(results, w.ORDER) + 4 * left < 12:
                raise ValueError("linked floor impossible")
            worst = max(worst, time.monotonic() - start)
            estimate = worst * left + (0 if teacher else 3600 * 0.93)
            with (out / (stage + "_projection.jsonl")).open("a") as f:
                f.write(
                    json.dumps(
                        dict(batch=batch, remaining_seconds=estimate, deadline=pc.deadline())
                    )
                    + "\n"
                )
            if pc.deadline_passed(time.time() + estimate):
                raise TimeoutError("projection exceeds cut")
    if replay(path, dry, students) != results:
        raise ValueError("bank mismatch")
    print(f">> {stage} complete", flush=True)


def identity(out: Path, dry: bool) -> str:
    """Bind the served weights and the downloaded resume state to the same fit."""
    import hashlib

    train = json.loads((out / "train/train_waveb.json").read_text())
    if train["steps"] != 32 or train["dry"] is not dry or train["final"] or not train["trained"]:
        raise ValueError("invalid learner")
    if set(train["files"]) != {
        "adapters/waveb/final/adapter_model.safetensors",
        "adapters/waveb/final/adapter_config.json",
        "adapters/waveb/resume.pt",
        "parity/hf_waveb_targets.json",
    }:
        raise ValueError("incomplete checkpoint")
    for name, h in train["files"].items():
        if hashlib.sha256((out / name).read_bytes()).hexdigest() != h:
            raise ValueError("checkpoint drift")
    return train["files"]["adapters/waveb/final/adapter_model.safetensors"]


def parity(rec: dict, dry: bool) -> None:
    """Require an explicitly resolved served U, including on a saved gate."""
    p = rec["parity"]
    if (
        rec["gate_ok"] is not True
        or rec["served"] is not True
        or (not dry and TAG not in rec["names"])
        or p["tag"] != TAG
        or p["passes"] is not True
        or p["parity_unresolved"] is not False
        or not p["tv_base_vs_attached"] > 0
    ):
        raise ValueError("unresolved learner")


def main() -> None:
    """Allow generation only after named, resolved learner parity in this run."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("gate", "proposals", "teachers"), required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path)
    args = ap.parse_args()
    out, dry = args.out, args.dry_run
    if pc.deadline_passed():
        raise TimeoutError("cut")
    sha = identity(out, dry)
    gate = out / "learner_gate.json"
    if args.stage == "gate":
        import c2_sds_pod as sds

        rec = sds.stage_gate(out, TAG, dry)
        parity(rec, dry)
        with gate.open("x") as f:
            json.dump(dict(sha256=sha, gate=rec), f)
    else:
        saved = json.loads(gate.read_text())
        parity(saved["gate"], dry)
        if saved["sha256"] != sha:
            raise ValueError("wrong learner gate")
        generate(out, args.stage == "teachers", dry, args.tokenizer)


if __name__ == "__main__":
    main()
