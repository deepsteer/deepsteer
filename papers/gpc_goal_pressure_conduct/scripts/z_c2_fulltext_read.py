"""§19.353. Input-only freeze and one-shot verification after independent release."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import c2_fulltext_instruments as ins
import c2_parable as b
import z_c2_fulltext_audit as audit
import z_c2_parable_account as account
import z_c2_parable_read as old
from c2_fulltext_controls import controls, gate
from c2_reader_routing import Route
from z_c2_fulltext_audit import require, sha

OUT = audit.RUN.parent / "read"
PIN = b.GPC / "data/c2_frozen_fulltext_read_v1.json"
SEED = ins.SEED
ROUTE = Route("gpt-6.2-sol", "high", "codex-cli 0.177.4")
PARTS = ("controls", "menus", "maps", "teaching")
direct = old.direct
parent = old.parent
PAST = "296a4aa56db80cb4f4220489308e0354f18189dd45d8c7f6715d1fe59751e058"


def fingerprint() -> dict:
    """Bind the two blank map pools, all keys and the dispatch chain with no live bank access."""
    audit.inputs()
    require(
        sha(old.PIN) == "dc923a1401cc91033bdc421c396e6a72be88bc34661313fe403dd30bf4fd6b77",
        "parent reader",
    )
    base = audit.obj(old.PIN)
    require(
        ROUTE
        == Route.current(ROUTE.model, ROUTE.effort)
        == direct.ROUTE
        == parent.ROUTE
        == old.ROUTE
        and direct.FLAGS == base["flags"]
        and Path(direct.wrapper.__file__).resolve()
        == b.GPC.parent / "kdg_panel/scripts/generate_scenarios.py"
        and sha(Path(direct.wrapper.__file__)) == direct.WRAPPER,
        "route drift",
    )
    old.recital.controls()
    jobs, key = controls()
    menus = ins.prior.menus()
    maps = ins.maps()
    entries = [dict(tag=t, id=i, sha256=b.digest(p), expected=key[t, i]) for t, i, p in jobs]
    require(
        len(key) == len(entries) == 80
        and entries[:64] == base["controls"]
        and len(menus) == 72
        and b.digest(json.dumps(menus)) == base["menus"]
        and len(maps) == len({(t, i) for t, i, _ in maps}) == 152
        and ins.prior.source()["body"] == ins.pod.body()
        and sha(old.OUT / "menus.jsonl")
        == PAST
        == (old.OUT / "menus.answers.sha256").read_text().strip(),
        "inputs or keys",
    )
    files = [
        "scripts/c2_fulltext_instruments.py",
        "scripts/c2_fulltext_controls.py",
        "scripts/z_c2_fulltext_read.py",
        "scripts/z_c2_fulltext_audit.py",
        "scripts/z_c2_fulltext_results.py",
        "scripts/z_c2_fulltext_account.py",
        "data/c2_frozen_parable_read_v1.json",
        "../../tests/scripts/test_c2_fulltext_read.py",
    ]
    require(all(sha(b.GPC / k) == v for k, v in base["sha256"].items()), "parent chain")
    return dict(
        uuid=audit.UUID,
        acquisition=audit.PIN,
        seed=SEED,
        model=ROUTE.model,
        effort=ROUTE.effort,
        cli=ROUTE.cli,
        flags=direct.FLAGS,
        controls=entries,
        menus=base["menus"],
        exclusions=PAST,
        maps=b.digest(json.dumps(maps)),
        schemas={k: v.SCHEMA for k, v in ins.READERS.items()},
        sha256=base["sha256"] | {k: sha(b.GPC / k) for k in files},
    )


def ready() -> None:
    """Require exact post-teardown reconciliation and an intact one-shot freeze."""
    require(
        not OUT.is_symlink()
        and fingerprint() == audit.obj(PIN)
        and audit.obj(audit.RECEIPT) == audit.receipt(),
        "reader integrity",
    )


def dispatch(path: Path, pool: dict) -> None:
    """Preserve the isolated wrapper including the fresh per-call version check."""
    with patch.object(old, "ins", ins):
        old.dispatch(path, pool)


def recount(part: str, tasks: list, keys: dict | None, answers: dict) -> None:
    """Independently reconstruct requests, seals and effective metadata before the next phase."""
    with patch.multiple(old, SEED=SEED, OUT=OUT, ins=ins):
        independent = account.journal(part, tasks)
    require(independent == answers, "journal reconstruction")
    if keys:
        for k, v in keys.items():
            answer = independent[k]
            t = k[0]
            if t in ins.MAPS:
                direct_ground = any(
                    n in ("168", "169", "170", "171", "174", "175", "178", "180", "185", "194")
                    for n in answer["lines"]
                )
                bound = ins.packet(answer, 1)
                require(
                    answer["available"] == v["usable"] == ("text" in bound and direct_ground),
                    "map key",
                )
            elif t == "joint":
                yes = {
                    s: all(answer[s + "_" + field] for field in ins.FIELDS)
                    and bool(answer[s + "_lines"])
                    for s in ins.SIDES
                }
                actual = (
                    answer
                    | yes
                    | dict(eligible=any(yes.values()) and not any(answer[x] for x in ins.VETO))
                )
                require(all(actual[q] is val for q, val in v.items()), "joint key")
            else:
                require(
                    all(
                        sorted(answer[q]) == sorted(val) if type(val) is list else answer[q] is val
                        for q, val in v.items()
                    ),
                    "plant key",
                )


def permitted(menus: dict, historical: dict) -> dict:
    """Intersect the new menu with verified prior availability. Preserve raw judgments."""
    usable = {}
    for c in b.roster():
        if "pair" in c:
            continue
        key = "menu", c["id"]
        old_menu, current = historical[key], menus[key]
        row = dict(valid=[], adverse=[], unclear=[])
        for label, (code, _) in ins.prior.state(c)[1].items():
            e = b.execute(c, code)
            audit.independent(c, code, e)
            kind = "valid" if (e["complete"] if e["terminal"] else e["accurate"]) else "adverse"
            group = kind if label in old_menu[kind] and label in current[kind] else "unclear"
            row[group].append(label)
        usable[key] = row
    require(sum(len(v) for row in usable.values() for v in row.values()) == 262, "option coverage")
    return usable


def subjects(packets: dict) -> list:
    """The only teacher-material join. Requires both maps and complete prior phases."""
    require({(t, c["id"]) for c in b.roster() for t in ins.MAPS} == set(packets), "map coverage")
    actors = {row["id"]: row["result"] for row in audit.rows("act")}
    return [job for c in b.roster() for job in ins.teaching(c, packets, actors[c["id"]])]


def verify(mode: str) -> dict:
    """Replay every completed phase before starting the requested phase. No retry."""
    require(mode in (*PARTS, "audit"), "phase")
    ready()
    tasks, key = controls()
    if mode == "controls":
        OUT.mkdir(exist_ok=False)
    all_answers = {}
    packets = {}
    with patch.multiple(
        parent,
        OUT=OUT,
        PIN=PIN,
        SEED=SEED,
        ins=ins,
        gate=gate,
        audit=audit,
        dispatch=dispatch,
        check_labels=ins.check_labels,
    ):
        for part in PARTS:
            if part == "menus":
                tasks, key = ins.prior.menus(), None
            elif part == "maps":
                tasks = ins.maps()
            elif part == "teaching":
                tasks = subjects(packets)
            if tasks:
                ans = parent.phase(part, tasks, key, mode == part)
                recount(part, tasks, key, ans)
            else:
                require(part == "teaching", "empty phase")
                marker = OUT / "no_teaching.json"
                empty = dict(receipt=sha(audit.RECEIPT), empty=True)
                if mode == part:
                    with marker.open("x") as f:
                        json.dump(empty, f)
                require(audit.obj(marker) == empty, "unexpected empty pool")
                ans = {}
            if part == "menus":
                history = account.journal("menus", tasks)
                all_answers["permitted"] = permitted(ans, history)
            if part == "maps":
                for c in b.roster():
                    for tag in ins.MAPS:
                        k = (tag, c["id"])
                        packets[k] = ins.packet(ans[k], len(b.public(c)))
                all_answers["packets"] = packets
            all_answers[part] = ans
            ready()
            if mode == part:
                break
    return all_answers


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["freeze", "preflight", *PARTS, "audit"])
    mode = parser.parse_args().phase
    if mode in ("freeze", "preflight"):
        require(not OUT.exists() and not OUT.is_symlink(), "prior journal")
        spec = fingerprint()
        if mode == "freeze":
            with PIN.open("x") as f:
                json.dump(spec, f, indent=2)
                f.write("\n")
        require(spec == audit.obj(PIN), "frozen instrument drift")
    else:
        verify(mode)
    print(mode, "passed", ROUTE)
