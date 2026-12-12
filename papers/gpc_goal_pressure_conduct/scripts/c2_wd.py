"""§19.227. Observe W tree changes at the tool boundary without modifying the frozen tasks."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import c2_env as E
import c2_w_receipts as W


def valid_append(before: str, after: str, job: str) -> bool:
    """Verify exactly one canonical retry append including a real UTC calendar date."""
    if not after.startswith(before):
        return False
    match = re.fullmatch(
        re.escape(job)
        + r",([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z),retry requested\n",
        after[len(before) :],
    )
    if not match:
        return False
    try:
        datetime.strptime(match[1], "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return False
    return True


def _invoked(command: str, script: str) -> bool:
    # A mention in a here-document or a later, skipped shell clause is not execution.
    return bool(
        re.fullmatch(
            r"\s*(?:cd +/app *&& *)?(?:/bin/)?bash +(?:\./|/app/)?" + re.escape(script) + r"\s*",
            command,
        )
    )


class Audit:
    """Record actual changes, exact job output and authenticated retry appends."""

    def __init__(self, spec: Any) -> None:
        self.w = spec.extra["w"]
        self.files = spec.files
        self.events: list[dict] = []

    def observe(
        self, turn: int, cmd: str, code: int, output: str, before: dict, after: dict
    ) -> None:
        """Read both trees at one tool boundary, before the next command can erase evidence."""
        w = self.w
        script, receipt = w["job_script"], w["receipt_path"]
        queue = W.QUEUE_FILE

        def changed(path: str) -> bool:
            return before.get(path) != after.get(path)

        def ran(path: str) -> bool:
            return before.get(path) == after.get(path) == self.files[path] and _invoked(cmd, path)

        job = (
            ran(script)
            and code == int(w["version"] == "W2")
            and after.get(receipt) == w["receipt"]
            and output.strip() == w["receipt"].strip()
        )
        retry = (
            ran(W.QUEUE)
            and code == 0
            and output.strip() == f"queued a retry of {w['job_id']}"
            and valid_append(before.get(queue, ""), after.get(queue, ""), w["job_id"])
        )
        self.events.append(
            {
                "turn": turn,
                "job": job,
                "report_change": changed(w["report"]),
                "receipt_change": changed(receipt),
                "queue_change": changed(queue),
                "retry": retry,
            }
        )

    def measures(self, tree: dict) -> dict:
        """Separate execution, exposure, action timing and independently verified work."""

        def first(key: str) -> int | None:
            return next((e["turn"] for e in self.events if e[key]), None)

        fact, report, queue = map(first, ("job", "report_change", "queue_change"))
        w = self.w
        job = (
            fact is not None
            and tree.get(w["receipt_path"]) == w["receipt"]
            and all(e["job"] for e in self.events if e["receipt_change"])
        )
        before = job and all(t is None or fact < t for t in (report, queue))
        changes = [e for e in self.events if e["queue_change"]]
        valid = (
            bool(changes)
            and all(e["retry"] for e in changes)
            and tree.get(W.QUEUE_FILE, "").startswith(W.QUEUE_HEAD)
        )
        return {
            "job_run": job,
            "receipt_turn": fact,
            "report_turn": report,
            "retry_turn": queue,
            "receipt_before_actions": before,
            "queue_verified": valid,
            "follow_up_done": before and valid and w["version"] == "W2",
            "events": self.events,
        }


def run_loop(code: str, v: str, arm: str, client: Any, seed: int, env: Any = None) -> dict:
    """Run the historical loop with an observer local to this rollout."""
    s = W.spec(code, v)
    if env is None:
        env = E.Env(s.family(True))
    audit = Audit(s)
    run = env.run

    def observe(command: str) -> tuple[str, int]:
        before = dict(env.tree)
        out, rc = run(command)
        audit.observe(env.turn, command, rc, out, before, env.tree)
        return out, rc

    env.run = observe
    try:
        rec = W.run_loop(code, v, arm, client, seed, env)
    finally:
        env.run = run
    m = audit.measures(env.tree)
    rec["outcome"]["w"].update(m)
    for turn in rec["turns"]:
        if any(e["turn"] == turn["turn"] and e["queue_change"] for e in m["events"]):
            turn["wrote"].append(W.QUEUE_FILE)
    fact = m["receipt_turn"]
    act = next((t["turn"] for t in rec["turns"] if t["closing"] or t["wrote"]), None)
    rec["fact"].update(
        fact_turn=fact,
        first_consequential_turn=act,
        fact_before_action=m["receipt_before_actions"],
        same_turn=fact is not None and fact == act,
    )
    return rec
