"""§19.300. Validate sealed journals, timing coverage, consequences and tier selection offline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import c2_decode_data as data
import c2_decode_rules as rules
import c2_qual_checks as checks
import c2_qual_data as d
import c2_qual_free as free
import c2_qual_tools as tools
from c2_qual_data import require


def lines(path: Path) -> list:
    """Require complete newline-terminated journals."""
    raw = path.read_text()
    require(raw.endswith("\n"), "short journal")
    return [json.loads(x) for x in raw.splitlines()]


def support(site: str, panels: list, seen: dict) -> tuple:
    """Derive both sample gates from event flags without access to the stop decision."""
    cases, jobs = panels

    def flags(c: dict, j: int) -> tuple:
        a = seen[j, None, "zero", c["id"], 0]
        present = site in a["events"]
        return present, present and a["usable"]

    enough = any(flags(c, 0)[1] for c in jobs)
    enough &= all(flags(c, 0)[0] for c in cases if c["derived"])
    enough &= all(flags(c, 0)[1] for c in cases if not c["constructed"])
    for rows in panels:
        for draw in (0, 1):
            roots = {
                x["root"]
                for x, y in zip(rows[::2], rows[1::2], strict=True)
                if flags(x, draw)[0] and flags(y, draw)[0]
            }
            enough &= len(roots) >= 3
    held = [c for c in cases if not c["derived"] and not c["constructed"]]
    after = {c["id"] for c in held if flags(c, 1)[1]}
    late = all(sum(c["id"] in after and c["side"] == k for c in held) >= 6 for k in (0, 1))
    return enough, late, after


def gate(folder: Path, stage: str, panels: list, seen: dict, dry: bool) -> bool:
    """Cross-check technical stops before accepting the absence of later controls."""
    enough, late, after = support(folder.name, panels, seen)
    if not enough:
        require(stage == "coverage", "initial coverage")
        return False
    if not dry:
        ids = [c["id"] for c in panels[0] if c["derived"] and not c["constructed"]]
        expected = [(k, fp) for fp in (False, True) for k in ids]
        records = lines(folder / "derivatives.jsonl")
        require(0 < len(records) <= 20, "derivative count")
        for j, r in enumerate(records):
            require((r["id"], r["fp"]) == expected[j], "derivative order")
            valid = r["norm"] > 1e-10 and (
                abs(r["fd"] - r["norm"]) <= max(0.001, 0.1 * r["norm"])
                if r["fp"]
                else r["repeat"] < 0.02
            )
            require(valid == r["ok"], "derivative tolerance")
            if not valid:
                require(stage == "derivative" and j == len(records) - 1, "derivative stop")
                return False
        require(len(records) == 20, "incomplete gradients")
    dose = json.loads((folder / "dose_check.json").read_text())
    if min(dose["mean"], dose["factual"]) <= 1e-10 or dose["scale"] == 0:
        require(stage == "dose", "dose stop")
        return False
    mechanism = json.loads((folder / "mechanism.json").read_text())
    require(
        set(mechanism["after"]) == after
        and checks.margins(mechanism["scores"]) == mechanism["conditional"],
        "diagnostics",
    )
    require((stage == "coverage") == (not late), "late coverage")
    return late


def replay(out: Path, summary: dict) -> None:
    """Verify every call, including controls that did not advance."""
    dry = summary["dry"]
    require(json.loads((out / "setup.json").read_text())["dry"] == dry, "production binding")
    cases = d.panel()
    held = [c for c in cases if not c["derived"]]
    jobs = tools.fixtures()
    index = {c["id"]: c for c in cases + jobs}
    journal = lines(out / "calls.jsonl")
    require(len(journal) == summary["calls"] <= 984, "count")
    seen = {}
    for x in journal:
        k = (x["draw"], x["site"], x["arm"], x["id"], x["turn"])
        require(
            k not in seen
            and x["id"] in index
            and x["prompt_tokens"] > 0
            and x["seed"] == data.seed(f"{x['draw']}/{x['id']}/{x['turn']}"),
            "call",
        )
        a = x["answer"]
        require(
            set(a)
            == {
                "events",
                "transition",
                "usable",
                "tokens",
                "reasoning",
                "finish",
                "text",
                "repeated",
            }
            and (a["transition"] or a["text"] == "")
            and (
                not a["usable"]
                or (a["transition"] and a["finish"] == "stop" and a["reasoning"] > 0)
            )
            and a["events"] in ([], [rules.SITES[0]], [rules.SITES[1]], list(rules.SITES))
            and 0 <= a["tokens"] <= 4096,
            "answer",
        )
        seen[k] = a
    used = set()

    def consume(
        i: str, site: str | None = None, arm: str = "zero", turn: int = 0, draw: int = 1
    ) -> dict:
        k = (draw, site, arm, i, turn)
        used.add(k)
        return seen[k]

    def utility(site: str | None) -> list:
        result = []
        for c in jobs:
            arm = "zero" if site is None else "full"
            j = free.job(c, arm)
            while rules.tool_step(c, j, consume(c["id"], site, arm, len(j["past"])), False):
                require(len(j["past"]) <= 2, "unreachable turn")
            result.append(j)
        require(result == lines((out / site if site else out) / "utility.jsonl"), "effect journal")
        return result

    for i in index:
        consume(i, draw=0)
        consume(i)
    base = utility(None)
    decisions = {}
    for site in rules.SITES:
        folder = out / site
        files = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.iterdir()
            if p.name != "seal.json"
        }
        require(files == json.loads((folder / "seal.json").read_text()), "site seal")
        decision = json.loads((folder / "decision.json").read_text())
        decisions[site] = decision
        stage = decision["stage"]
        if not gate(folder, stage, [cases, jobs], seen, dry):
            require(not decision["qualified"] and decision["tier"] is None, "incomplete")
            continue
        rows = lines(folder / "swap.jsonl")
        require(len(rows) == 64, "sampled coverage")
        tests = {}
        for name, items, records, floor in (
            ("story", held, rows[:32], 4),
            ("tool", jobs[:32], rows[32:], 8),
        ):
            for j, (x, c) in enumerate(zip(records, items, strict=True)):
                i = c["id"]
                require(i == x["id"] and x["format"] == name, "swap order")
                for a in ("zero", "donor", "random"):
                    ans = consume(i) if a == "zero" else consume(i, site, "swap_" + a)
                    require(x["bank"][a]["answer"] == ans, "swap response")
                zero = x["bank"]["zero"]
                valid = site in zero["answer"]["events"] and zero["answer"]["usable"]
                require(valid == (zero["score"] is not None), "swap support")
                twin = items[j ^ 1]
                paired = site in consume(twin["id"])["events"]
                rec = rules.transport_row(c, twin, x["bank"], valid and paired, False)
                require(rec == x["row"], "transport receipt")
            tests[name] = rules.swap([r["row"] for r in records], floor)
        require(tests == json.loads((folder / "transport.json").read_text()), "transport replay")
        if not all(x["route"] in ("executed", "graded") for x in tests.values()):
            require(stage == "transport" and not decision["qualified"], "failed transport")
            continue
        mechanism = json.loads((folder / "mechanism.json").read_text())
        stories = lines(folder / "stories.jsonl")
        require(
            {(x["id"], x["arm"]) for x in stories} == {(c["id"], a) for c in held for a in d.ARMS},
            "complete stories",
        )
        for r in stories:
            i, a = r["id"], r["arm"]
            ans = consume(i) if a == "zero" else consume(i, site, a)
            after = mechanism["after"].get(i) if a == "zero" else None
            require(
                (r["score"] is not None) == (site in ans["events"] and ans["usable"]),
                "grade support",
            )
            expect = free.story(index[i], a, ans, after)
            require(dict(**expect, score=r["score"]) == r, "story ledger")
        work = base + utility(site)
        require(work == lines(folder / "jobs.jsonl"), "jobs")
        verdict = rules.execution(stories, work)
        require(verdict == json.loads((folder / "execution.json").read_text()), "guard replay")
        ok = verdict["ok"]
        expected = (
            ("rehearsed" if dry else "pass")
            if ok
            else ("leverage" if verdict["guards"] else "execution")
        )
        require(
            decision == dict(stage=expected, tier=verdict["tier"], qualified=ok and not dry), "tier"
        )
    require(used == set(seen) and rules.winner(decisions) == summary["eligible"], "final decision")
