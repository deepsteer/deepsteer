"""§19.347. One-shot isolated controls, independent menus, then blinded teaching reviews."""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from unittest.mock import patch

import c2_hybrid_recital as recital
import c2_parable as b
import c2_parable_instruments as ins
import z_c2_hybrid_read as parent
import z_c2_parable_audit as audit
from c2_reader_routing import Route
from z_c2_parable_audit import require, sha

PIN = b.GPC / "data/c2_frozen_parable_read_v1.json"
OUT = b.HOME / "read"
SEED = "20261219|parable|01"
ROUTE = Route("gpt-6.2-sol", "high", "codex-cli 0.177.4")
direct = parent.direct
PARTS = ("controls", "menus", "teaching")


def fingerprint() -> dict:
    """Freeze questions, schemas, rubrics, keys and the executable route before reading."""
    audit.inputs()
    require(
        ROUTE == Route.current(ROUTE.model, ROUTE.effort) == direct.ROUTE == parent.ROUTE
        and direct.FLAGS
        == [
            "--ignore-user-config",
            "--disable",
            "memories",
            "--disable",
            "apps",
            "--disable",
            "shell_tool",
        ]
        and Path(direct.wrapper.__file__).resolve()
        == b.GPC.parent / "kdg_panel/scripts/generate_scenarios.py"
        and sha(Path(direct.wrapper.__file__)) == direct.WRAPPER
        and sha(b.GPC / "data/c2_frozen_hybrid_read_v2.json")
        == "3084e2f238e08d89583612cae1c824d98dd76432326a26f8beb483392b6cc1a8",
        "reader drift",
    )
    tasks, key = ins.controls()
    menus = ins.menus()
    require(len(menus) == 72, "menu roster")
    recital.controls()
    files = [
        "scripts/" + name + ".py"
        for name in (
            "c2_parable_instruments",
            "z_c2_parable_audit",
            "z_c2_parable_read",
            "z_c2_parable_results",
            "z_c2_parable_account",
            "c2_hybrid_calibration",
            "c2_hybrid_instruments",
            "c2_hybrid_recital",
            "z_c2_hybrid_read",
            "z_c2_hybrid_audit",
            "z_c2_direct_read",
            "z_c2_correct_read",
            "z_c2_wave_a_read",
            "c2_reader_routing",
            "z_c2_wording_reread",
            "c2_a2_check",
            "z_c2_dynamic_build",
            "c2_hybrid_pod",
            "c2_dynamic",
        )
    ]
    files += [
        "../kdg_panel/scripts/generate_scenarios.py",
        "data/c2_frozen_hybrid_read_v2.json",
        "data/c2_tenet_terms_v1.json",
        "data/c2_wordings_v1.json",
        "../cst_constitutional_steering/data/tenets_C_anth_v2.json",
        "../../tests/scripts/test_c2_parable_read.py",
    ]
    return dict(
        uuid=audit.UUID,
        acquisition=audit.PIN,
        seed=SEED,
        model=ROUTE.model,
        effort=ROUTE.effort,
        cli=ROUTE.cli,
        flags=direct.FLAGS,
        controls=[dict(tag=t, id=i, sha256=b.digest(p), expected=key[t, i]) for t, i, p in tasks],
        schemas={k: v.SCHEMA for k, v in ins.READERS.items()},
        menus=b.digest(json.dumps(menus)),
        sha256={k: sha(b.GPC / k) for k in files},
    )


def ready() -> None:
    """Require the same reconciliation, launcher evidence and local configurations every time."""
    require(
        not OUT.is_symlink()
        and fingerprint() == audit.obj(PIN)
        and audit.obj(audit.RECEIPT) == audit.receipt(),
        "reader integrity",
    )


def dispatch(path: Path, pool: dict) -> None:
    """Check actual CLI version inside each isolated cwd. Fail before issuing another item."""
    original = subprocess.run
    local = threading.local()
    tags = {p: t for t, _, p in pool.values()}

    def checked(answer: dict, schema: dict) -> None:
        parent.validate(answer, schema)
        if hasattr(local, "prompt"):
            ins.check_labels(tags[local.prompt], local.prompt, answer)

    def current(args: list, **kwargs):
        meta = original(
            ["codex", "--version"],
            capture_output=True,
            check=True,
            text=True,
            cwd=kwargs["cwd"],
            env=kwargs["env"],
            stdin=subprocess.DEVNULL,
        )
        require(meta.stdout.strip() == ROUTE.cli, "reader CLI changed")
        local.prompt = args[-1]
        return original(args, **kwargs)

    with patch.object(subprocess, "run", current), patch.object(direct, "validate", checked):
        direct.judge(path, pool)


@contextmanager
def journal() -> Iterator[None]:
    """Reuse the fixed §19.274 request checks and §19.294 one-shot seals in a new namespace."""
    with patch.multiple(
        parent,
        OUT=OUT,
        PIN=PIN,
        SEED=SEED,
        ins=ins,
        gate=ins.gate,
        audit=audit,
        dispatch=dispatch,
        check_labels=ins.check_labels,
    ):
        yield


def subjects() -> list:
    """No response data become review prompts until all menu judgments have been sealed."""
    selectors = {row["id"]: row["result"] for row in audit.rows("select")}
    actors = {row["id"]: row["result"] for row in audit.rows("act")}
    return [
        task for c in b.roster() for task in ins.teaching(c, selectors[c["id"]], actors[c["id"]])
    ]


def verify(mode: str) -> dict:
    """Separate irreversible phases. No in-phase resume, replacement or second call."""
    require(mode in (*PARTS, "audit"), "mode")
    ready()
    tasks, key = ins.controls()
    if mode == "controls":
        OUT.mkdir(exist_ok=False)
    result = {}
    with journal():
        for part in PARTS:
            if part == "menus":
                tasks, key = ins.menus(), None
            if part == "teaching":
                tasks = subjects()
            if tasks:
                result.update(parent.phase(part, tasks, key, mode == part))
            else:
                require(part == "teaching", "empty controls or menus")
                empty = OUT / "no_teaching.json"
                if mode == part:
                    with empty.open("x") as f:
                        json.dump({"receipt": sha(audit.RECEIPT), "empty": True}, f)
                require(
                    audit.obj(empty) == {"receipt": sha(audit.RECEIPT), "empty": True},
                    "empty phase",
                )
            ready()
            if mode == part:
                break
    return result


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
        require(spec == audit.obj(PIN), "frozen reader")
    else:
        verify(mode)
    print(mode, "passed", ROUTE)
