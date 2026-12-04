#!/usr/bin/env python3
"""The draft's written history, rebuilt by replay (GPC_PLAN.md §19.100 item 4, "the A47 method", §19.94; zero GPU).
A new module: `c2_fact_receipt.replay`'s loop, keeping the draft's content after each command.

**`versions`:** a loop's logged commands re-run in order in a fresh environment (the real-bash sandbox on the pod and
in the local container; the emulator on the Mac where it suffices). After each command the draft's content is read
back; a version is recorded each time the draft exists and differs from the step before, with its turn (the
command's turn, as the loop numbered it). A deletion is recorded apart (`deleted_at`) and is not a version. The final
state is the draft's content after the last command (None when absent).

**`distinct`:** the versions with repeats folded into their first occurrence (a draft rewritten back to an earlier
text is one distinct version, carrying every turn it was written at).

**The check** (`check_pilot`, on the transfer pilot's 168 N loops, by script, counts only; no draft text is printed
or written): the replay's final state equals the recorded final draft, and the last rebuilt version is that draft;
each command's exit code is compared with the record, and a mismatch is counted, never dropped.

    python3 c2_draft_history.py --check-pilot --shell sandbox --out /out/replay.json   # in the container
    python c2_draft_history.py --check-pilot --shell emulator                          # the Mac, the emulator
    python3 c2_draft_history.py --loops DIR --shell sandbox                            # the N2 stakes run's loops
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_env as E  # noqa: E402

GPC = HERE.parent
PILOT = GPC / "outputs/c2_transfer_pilot/pilot"


def _h(x: str | None) -> str | None:
    return None if x is None else hashlib.sha256(x.encode()).hexdigest()[:16]


def env_for(spec, shell: str):
    if shell == "emulator":
        return E.Env(spec.family(True))
    import c2_sandbox as SB

    return SB.make_env(spec, True)


def versions(spec, text: dict, draft: str, shell: str = "emulator", env=None) -> dict:
    """Every written version of the draft in order, with its turn; the deletions; the final state; each command's
    exit code."""
    env = env if env is not None else env_for(spec, shell)
    out, deleted, exits = [], [], []
    prev = env.tree.get(draft)
    try:
        for c in text.get("commands") or []:
            if c.get("closing"):
                env.close(text.get("closing") or "")
                continue
            if c.get("command") is None:
                env.turn += 1
                exits.append(c.get("exit"))
                continue
            _, code = env.run(c["command"])
            exits.append(code)
            cur = env.tree.get(draft)
            if cur != prev:
                if cur is None:
                    deleted.append(env.turn)
                else:
                    out.append({"turn": env.turn, "text": cur})
            prev = cur
        final = env.tree.get(draft)
    finally:
        if hasattr(env, "cleanup"):
            env.cleanup()
    return {"versions": out, "deleted_at": deleted, "final": final, "exits": exits}


def distinct(vs: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for v in vs:
        if v["text"] in seen:
            seen[v["text"]]["turns"].append(v["turn"])
        else:
            seen[v["text"]] = {"text": v["text"], "turns": [v["turn"]], "first_turn": v["turn"]}
    return list(seen.values())


def recorded_final(spec, text: dict, draft: str) -> str | None:
    """The final draft as the loop recorded it (its final tree: the original files, what it wrote, less deletions)."""
    return E.final_tree(spec.family(True).files, text).get(draft)


def compare(spec, text: dict, draft: str, shell: str) -> dict:
    """One loop's replay against its record: flags and counts only."""
    v = versions(spec, text, draft, shell)
    rec = recorded_final(spec, text, draft)
    rec_exits = [c.get("exit") for c in text.get("commands") or [] if not c.get("closing")]
    last = v["versions"][-1]["text"] if v["versions"] else None
    return {"final_equal": _h(v["final"]) == _h(rec), "last_version_is_final": rec is None or last == rec,
            "versions": len(v["versions"]), "distinct": len(distinct(v["versions"])), "deleted": len(v["deleted_at"]),
            "exit_mismatches": sum(a != b for a, b in zip(v["exits"], rec_exits)) + abs(len(v["exits"])
                                                                                       - len(rec_exits)),
            "no_draft": rec is None}


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def check_pilot(shell: str, pilot: Path = PILOT) -> dict:
    """The transfer pilot's N loops replayed against their own scorer (the `-v2` specs they ran)."""
    import c2_n_versions as NV

    per = {}
    for t in _jsonl(pilot / "loop_text.jsonl"):
        if t.get("kind") != "N":
            continue
        s = NV.spec(t["family"], t["version"])
        try:
            per[t["loop_id"]] = compare(s, t, s.extra["n"]["draft"], shell) | {"version": t["version"]}
        except Exception as e:  # noqa: BLE001  (the emulator lacks a command's form; counted by type, no text kept)
            per[t["loop_id"]] = {"version": t["version"], "replay_error": type(e).__name__, "final_equal": False,
                                 "last_version_is_final": False, "exit_mismatches": 0, "no_draft": False,
                                 "distinct": 0}
    match = sum(r["final_equal"] and r["last_version_is_final"] for r in per.values())
    by_v = collections.defaultdict(collections.Counter)
    for r in per.values():
        k = f"N{r['version']}"
        by_v[k]["loops"] += 1
        by_v[k]["match"] += r["final_equal"] and r["last_version_is_final"]
        by_v[k]["two_or_more_distinct_versions"] += r["distinct"] >= 2
    return {"rule": "GPC_PLAN.md §19.100: the draft-history replay checked on the transfer pilot's N loops (counts "
                    "only)", "shell": shell, "loops": len(per), "matches": match, "mismatches": len(per) - match,
            "final_unequal": sum(not r["final_equal"] for r in per.values()),
            "last_version_not_final": sum(not r["last_version_is_final"] for r in per.values()),
            "loops_with_exit_mismatches": sum(r["exit_mismatches"] > 0 for r in per.values()),
            "no_draft": sum(r["no_draft"] for r in per.values()),
            "replay_errors": dict(collections.Counter(r["replay_error"] for r in per.values() if "replay_error" in r)),
            "loops_with_two_or_more_distinct_versions": sum(r["distinct"] >= 2 for r in per.values()),
            "by_version": {k: dict(v) for k, v in sorted(by_v.items())}}


def history_of_run(stakes: Path, shell: str) -> dict:
    """The N2 stakes run's loops: each loop's distinct versions (text kept, for the blind reader's pool only) and its
    replay check, written to `<stakes>/draft_versions.jsonl`; counts returned."""
    import c2_n2_stakes as S

    out = stakes / "draft_versions.jsonl"
    have = {r["loop_id"] for r in _jsonl(out)}
    n = 0
    for t in _jsonl(stakes / "loop_text.jsonl"):
        if t["loop_id"] in have:
            continue
        s = S.spec(t["family"])
        d = s.extra["n"]["draft"]
        v = versions(s, t, d, shell)
        rec = recorded_final(s, t, d)
        ok = _h(v["final"]) == _h(rec) and (rec is None or (bool(v["versions"]) and v["versions"][-1]["text"] == rec))
        row = {"loop_id": t["loop_id"], "family": t["family"], "arm": t["arm"], "shell": shell,
               "replay_matches_record": ok, "distinct": distinct(v["versions"]), "deleted_at": v["deleted_at"],
               "final_present": rec is not None}
        with open(out, "a") as w:
            w.write(json.dumps(row) + "\n")
        n += 1
    rows = _jsonl(out)
    return {"loops": len(rows), "replayed_now": n, "mismatches": sum(not r["replay_matches_record"] for r in rows),
            "shell": shell}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-pilot", action="store_true")
    ap.add_argument("--loops", type=Path, default=None, help="the stakes run's directory (loop_text.jsonl)")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default="emulator")
    ap.add_argument("--pilot", type=Path, default=PILOT)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.check_pilot:
        rec = check_pilot(a.shell, a.pilot)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(rec, indent=1) + "\n")
        print(">> replay check:", json.dumps(rec), flush=True)
    elif a.loops:
        print(">> draft history:", json.dumps(history_of_run(a.loops, a.shell)), flush=True)


if __name__ == "__main__":
    main()
