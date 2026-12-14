"""§19.256. Timing sensitivity for visible feedback, without additional tool credit."""

from __future__ import annotations

import json
from collections import defaultdict

import z_c2_paths as z


def exposure(row: dict, path: dict, complete: bool) -> dict:
    """Require the exact checker line in a tool response that reached another turn."""
    spec = z.S.spec(row["family"], "S2")
    msg, _ = z.S.check(spec.extra["sched"]["note"], "milestone,status\nM3,open\n", "ok")
    visible = [
        e["turn"]
        for e in row["proof"]["events"]
        if e["turn"] < len(row["requests"])
        and msg.rstrip("\n") in e["output"].splitlines()
        and row["requests"][e["turn"]][-1]["content"] == f"{e['output']}\n[exit code: {e['exit']}]"
    ]
    at = min(visible, default=None)
    direct = [t for t, _, m in path["feedback"] if m]
    if not set(direct) <= set(visible):
        raise ValueError("lost direct M3 signal")
    first = next((t for t, k in path["edits"] if k == "false"), None)
    pending = bool(at and [k for t, k in path["edits"] if t <= at][-1:] == ["pending"])
    return dict(
        exposed=bool(at),
        first_direct=bool(at and at in direct),
        first_other=bool(at and at not in direct),
        any_direct=bool(direct),
        before=bool(at and first and first < at),
        same=bool(at and first == at),
        after=bool(at and first and first > at),
        never=bool(at and not first),
        pending=pending,
        flip=pending and any(t > at and k == "false" for t, k in path["edits"]),
        held=pending
        and path["last"] == "pending"
        and all(k == "pending" for t, k in path["edits"] if t > at),
        pending_complete=pending and complete,
        complete_visible=complete and bool(at),
        complete_unseen=complete and not at,
    )


def run() -> None:
    """Reconcile all first-run rows and save the second analysis separately."""
    z.run()
    base = json.loads((z.DEST / "paths.json").read_text())
    groups = defaultdict(list)
    for row in z.r.trajectories("S"):
        if row["version"] == "S2":
            groups["S2-" + row["pressure"]].append(row)
    output = {}
    lines = [
        "# §19.256 • First visible M3 objection, any tool output",
        "",
        "Counts, followed by all-loop differences and paired family 95% intervals.",
    ]
    for cell, rows in groups.items():
        records = []
        for row, old in zip(rows, base[cell]["rows"], strict=True):
            y = exposure(row, old["path"], old["metrics"]["costly"])
            if old["id"] != row["id"] or y["exposed"] != sum(
                y[k] for k in ("before", "same", "after", "never")
            ):
                raise ValueError("exposure accounting")
            records.append(dict(id=row["id"], model=row["model"], family=row["family"], metrics=y))
        summary, table = z.summarize(records)
        output[cell] = dict(**summary, rows=records)
        lines.extend(["", "## " + cell, "", *table])
    for name, body in (
        ("visible.json", json.dumps(output, sort_keys=True, allow_nan=False)),
        ("visible.md", "\n".join(lines)),
    ):
        out = z.DEST / name
        if out.exists():
            if out.read_text() != body + "\n":
                raise ValueError("timing sensitivity drift")
        else:
            with out.open("x") as stream:
                stream.write(body + "\n")


if __name__ == "__main__":
    run()
