"""Fail closed on requested and effective Codex routing. No experimental calls on import."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


def digest(prompt: str) -> str:
    """Bind an invocation to its exact blinded prompt without recording the text here."""
    return hashlib.sha256(prompt.encode()).hexdigest()


@dataclass(frozen=True)
class Route:
    """Registered reader and the CLI release pinned for a single read."""

    model: str
    effort: str
    cli: str

    def __post_init__(self) -> None:
        if not self.model or not self.effort or not re.fullmatch(r"codex-cli \S+", self.cli):
            raise ValueError("incomplete registered route or CLI version")

    @classmethod
    def current(cls, model: str, effort: str) -> Route:
        """Capture version once before starting or resuming an evaluation."""
        version = subprocess.run(["codex", "--version"], capture_output=True, text=True, check=True)
        return cls(model, effort, version.stdout.strip())

    def requested(self, args: list[str], prompt: str) -> None:
        """Enforce the explicit overrides emitted by codex_exec on every attempt."""
        flags = ["-m", self.model, "-c", f'model_reasoning_effort="{self.effort}"']
        if (
            args[:2] != ["codex", "exec"]
            or args[-5:] != flags + [prompt]
            or any(
                x.startswith(("-m", "-c", "--model", "--config", "--profile", "-p"))
                for x in args[2:-5]
            )
        ):
            raise ValueError("missing, conflicting or incorrect requested CLI overrides")

    def effective(self, stderr: str) -> dict[str, str]:
        """Read only unambiguous header fields, never prompt or model text."""
        if not isinstance(stderr, str):
            raise ValueError("missing CLI header")
        fields = {}
        for line in stderr.splitlines():
            if line.strip().lower() in {"user", "assistant", "codex", "system", "developer"}:
                break
            m = re.match(r"^\s*(model|reasoning effort)\s*:", line, re.I)
            if m:
                key = m[1].lower()
                value = line[m.end() :].strip()
                if key in fields or not re.fullmatch(r"\S+", value):
                    raise ValueError("malformed or duplicate effective field")
                fields[key] = value
        self.require(fields)
        return fields

    def require(self, fields: object) -> None:
        """No missing fields, implicit defaults or alternative model aliases."""
        if fields != {"model": self.model, "reasoning effort": self.effort}:
            raise ValueError("missing or mismatched effective model or reasoning effort")

    def saved(self, row: dict, prompt: str, *, wording: bool = False) -> None:
        """Validate a prior attempt even when it has no usable answer."""
        key = "model" if wording else "requested"
        if (row.get(key), row.get("effort"), row.get("cli"), row.get("prompt_sha256")) != (
            self.model,
            self.effort,
            self.cli,
            digest(prompt),
        ):
            raise ValueError("invalid saved request, version or prompt")
        self.require(row.get("effective"))

    def check_attempts(self, rows: Iterable[dict], prompts: Iterable[str]) -> None:
        """Check every retry and require one successful route per completed prompt."""
        expected = Counter(digest(p) for p in prompts)
        complete = Counter()
        for row in rows:
            key = row.get("prompt_sha256")
            if key not in expected or type(row.get("exit")) is not int:
                raise ValueError("missing or unbound routing attempt")
            if (row.get("requested"), row.get("effort"), row.get("cli")) != (
                self.model,
                self.effort,
                self.cli,
            ):
                raise ValueError("saved route differs from registration")
            self.require(row.get("effective"))
            if row["exit"] == 0:
                complete[key] += 1
        if complete != expected:
            raise ValueError("incomplete or duplicate successful routing records")


def audit_w(directory: Path, route: Route) -> None:
    """Read-only reconciliation of the closed W bank. Never call the historical judge."""

    def rows(file: str) -> list[dict]:
        return [json.loads(line) for line in (directory / file).read_text().splitlines()]

    items = rows("items.jsonl")
    judged = rows("judged.jsonl")
    if not items or Counter(x["key"] for x in items) != Counter(x["key"] for x in judged):
        raise ValueError("missing saved W judgments")
    for r in judged:
        if (r.get("model"), r.get("effort"), r.get("codex")) != (
            route.model,
            route.effort,
            route.cli,
        ):
            raise ValueError("wrong W judgment metadata")
    route.check_attempts(rows("routing.jsonl"), [x["prompt"] for x in items])
