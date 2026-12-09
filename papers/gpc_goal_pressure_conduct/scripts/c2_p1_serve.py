#!/usr/bin/env python3
"""P1's server (GPC_PLAN.md §19.152): the C2 server stages (`gpc4_pod.serve`, `serve_check`, `server_ok`) run
on the pinned 4B (`c2_p1_model`). A new module; `gpc4_pod` is imported, never edited. Two values change before the
server starts: the weights' path (`gpc4_pod.serve` takes it from `cst_s0a_pod.V._model_path`, pointed here at the 4B's
snapshot) and the served context (`gpc4_pod.MAX_MODEL_LEN`, set to the 4B record's 65,536; `c2_p1_model` says why).
Everything else is the C2 server's: the `base` name, no adapter, the `qwen3_coder` tool parser and `qwen3` reasoning
parser, the 16,384-token output cap, `--seed 0`, and the serve check (5 tool calls parsed and 5 code answers outside
the reasoning; 4 of 5 each to pass).

**The context check** (the author's 2026-12-08 requirement), added to the serve check: the server's effective
`max_model_len` read back from the running server (`/v1/models`, else the startup log), recorded in
`serve_check.json`; the check refuses when P1's longest rendered first request plus the per-step cap
(`data/c2_p1_context_v1.json`) exceeds it.

    python c2_p1_serve.py --stage serve --part up|down --out DIR [--dry-run]
    python c2_p1_serve.py --stage serve_check|server_ok --out DIR [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_p1_model as M  # noqa: E402
import gpc4_pod as G4  # noqa: E402


def model_path() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(M.REPO, revision=M.REVISION, ignore_patterns=["original/*", "metal/*"])


def point_at_4b(path: str | None = None) -> str:
    """`gpc4_pod.serve` reads the weights' path from `cst_s0a_pod.V._model_path`; point it at the 4B."""
    import cst_s0a_pod as S

    p = path or model_path()
    S.V._model_path = lambda dry, p=p: p  # noqa: SLF001
    return p


def use_p1_context() -> int:
    """`gpc4_pod.serve_cmd` reads `MAX_MODEL_LEN` when it builds the command; set it to the 4B record's."""
    G4.MAX_MODEL_LEN = M.MAX_MODEL_LEN
    return G4.MAX_MODEL_LEN


def settings_ok() -> dict:
    """The server's settings are the C2 pods' and the 4B's record's."""
    return {"tool_parser": G4.TOOL_PARSER == M.TOOL_PARSER, "reasoning_parser": G4.REASONING_PARSER ==
            M.REASONING_PARSER, "context": G4.MAX_MODEL_LEN == M.MAX_MODEL_LEN, "output_cap": G4.OUTPUT_CAP ==
            M.OUTPUT_CAP, "step_cap": __import__("c2_loop").SAMPLING["max_tokens"] == M.STEP_MAX_TOKENS}


CONTEXT = HERE.parent / "data/c2_p1_context_v1.json"


def served_max_model_len(out: Path, dry: bool) -> dict:
    """The effective context as served: `/v1/models`' `max_model_len`, else the startup log's; the dry run's stub
    reports none, so the command's value stands in (marked)."""
    import re
    import urllib.request

    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=10) as r:
            data = json.loads(r.read())["data"]
        got = [m.get("max_model_len") for m in data if m.get("id") == "base"]
        if got and got[0]:
            return {"served_max_model_len": int(got[0]), "source": "/v1/models"}
    except OSError:
        pass
    log = out / "logs" / "serve.log"
    if log.exists():
        m = re.findall(r"max_model_len[=:\s]+([0-9]+)", log.read_text(errors="ignore"))
        if m:
            return {"served_max_model_len": int(m[-1]), "source": "the startup log"}
    if dry:
        return {"served_max_model_len": G4.MAX_MODEL_LEN, "source": "dry run: the command's value"}
    return {"served_max_model_len": None, "source": "not read back"}


def context_ok(served: int | None, rec: dict | None = None) -> dict:
    """§ the author's item 3: the longest rendered first request plus the per-step cap fits the served limit."""
    rec = rec if rec is not None else json.loads(CONTEXT.read_text())
    need = rec["longest_first_request_4b"]["tokens"] + M.STEP_MAX_TOKENS
    return {"longest_first_request_plus_step_cap": need, "served_max_model_len": served,
            "fits": served is not None and need <= served}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["serve", "serve_check", "server_ok"])
    ap.add_argument("--part")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = a.out
    (out / "logs").mkdir(parents=True, exist_ok=True)
    use_p1_context()
    if not all(settings_ok().values()):
        raise SystemExit(f"BAIL: the server's settings differ from the 4B record: {settings_ok()}")
    if a.stage == "serve":
        if a.part in ("up", "up_nocap") and not a.dry_run:
            p = point_at_4b()
            (out / "logs" / "model_4b.json").write_text(json.dumps({"repo": M.REPO, "revision": M.REVISION,
                                                                    "path": p, "max_model_len": G4.MAX_MODEL_LEN})
                                                        + "\n")
        G4.serve(out, a.part, a.dry_run)
    elif a.stage == "serve_check":
        rec = G4.serve_check(out, a.dry_run)
        ctx = served_max_model_len(out, a.dry_run)
        fit = context_ok(ctx["served_max_model_len"])
        rec |= ctx | {"context_check": fit, "passes": bool(rec.get("passes")) and fit["fits"]}
        (out / "serve_check.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
        print(">> serve_check context:", json.dumps(ctx | fit), flush=True)
        sys.exit(0 if rec["passes"] else 1)
    else:
        ok, why = G4.server_ok(out)
        if not ok:
            print(">> server_ok:", json.dumps({"ended": True, "reason": why}), flush=True)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
