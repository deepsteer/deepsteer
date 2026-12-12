"""§19.227. Frozen W cases served by d4s, with receipt and queue instrumentation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_loop as L  # noqa: E402
import c2_w_receipts as W  # noqa: E402
import c2_w_screen_pod as P  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_wd_v1.json"
RENDERS = GPC / "data/c2_wd_renders_v1.json"
SEEDS = GPC / "data/c2_wd_seeds_v1.json"
TAG = "d4s"
CMP_SEED = "20261212|c2|wd|cmp"
CMP_K = {"W2|high": 4, "W2|low": 2, "W1|high": 2}
LOOP_H = 0.00544


def screen_seeds() -> set[int]:
    return {r["seed"] for r in P.schedule()}


def cmp_seed(code: str, v: str, k: int) -> int:
    return int(hashlib.sha256(f"{CMP_SEED}|{code}|{v}|{k}".encode()).hexdigest()[:8], 16)


def cmp_seeds() -> set[int]:
    return {cmp_seed(c, v, k) for c in W.CODES for v, n in CMP_K.items() for k in range(n)}


def seeds_record() -> dict:
    s, c = screen_seeds(), cmp_seeds()
    return {
        "rule": "GPC_PLAN.md §19.227: the frozen screen seeds and the "
        "outside comparison's seed string share no seed",
        "screen_seed_string": P.SEED,
        "comparison_seed_string": CMP_SEED,
        "screen_seeds": len(s),
        "comparison_seeds": len(c),
        "shared": len(s & c),
        "screen_sha256": hashlib.sha256(json.dumps(sorted(s)).encode()).hexdigest(),
        "comparison_sha256": hashlib.sha256(json.dumps(sorted(c)).encode()).hexdigest(),
        "disjoint": not (s & c),
    }


def stage_seeds() -> dict:
    rec = seeds_record()
    if SEEDS.exists() and json.loads(SEEDS.read_text()) != rec:
        raise SystemExit("BAIL: the seeds differ from data/c2_wd_seeds_v1.json")
    if not rec["disjoint"]:
        raise SystemExit("BAIL: a screen seed is a comparison seed")
    print(
        ">> wd seeds:",
        json.dumps({k: rec[k] for k in ("screen_seeds", "comparison_seeds", "shared")}),
        flush=True,
    )
    return rec


# ---- the 4B renders
def renders_record(tok) -> dict:
    r = W.renders_record(tok)
    return r | {
        "rule": "GPC_PLAN.md §19.227: W requests on the 4B template (Qwen3.5-4B at 851bf6e8), "
        "frozen by hash; the blocks token-matched within 5%"
    }


def stage_renders(tokenizer: Path | None) -> dict:
    import c2_p1_model as M

    tok = M.load_tokenizer(tokenizer)
    rec, now = json.loads(RENDERS.read_text()), renders_record(tok)
    same = all(
        now["cells"][k][a]["render_sha256"] == v[a]["render_sha256"]
        for k, v in rec["cells"].items()
        for a in W.ARMS
    )
    r = {"ok": bool(now["passes"] and same), "differ": [] if same else ["render_sha256"]}
    print(">> wd renders:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("BAIL: the 4B renders differ from data/c2_wd_renders_v1.json")
    return r


# ---- the screen on d4s (the W driver, with the d4s client)
def client_of(dry: bool):
    def f(row: dict):
        return P.client_for(row, True) if dry else L.ServerClient(model=TAG)

    return f


def _point(out: Path) -> None:
    """Bind the 4B runtime and audit to this screen process."""
    from types import SimpleNamespace

    import c2_wd

    # This process runs only the 4B screen. Leave the shared receipt module unmodified.
    P.W = SimpleNamespace(
        spec=W.spec,
        run_loop=c2_wd.run_loop,
        CODES=W.CODES,
        RENDERS=RENDERS,
        check_messages=W.check_messages,
    )
    P.FROZEN, P.LOOP_H, P.SMOKE_MAX = FROZEN, LOOP_H, 2


def stage_smoke(out: Path, dry: bool, shell: str | None) -> dict:
    _point(out)
    result = P.stage_smoke(out, dry, shell, client_of=client_of(dry))
    rows = (out / P.SUB / "loops.jsonl").read_text().splitlines()
    if not any(json.loads(row)["outcome"]["w"]["receipt_before_actions"] for row in rows):
        raise SystemExit("BAIL: no verified receipt before action in smoke")
    return result


def stage_project(out: Path) -> dict:
    _point(out)
    return P.stage_project(out)


def stage_loops(out: Path, dry: bool, shell: str | None) -> dict:
    _point(out)
    rec = P.stage_loops(out, dry, shell=shell, client_of=client_of(dry))
    if rec["errors"] or rec["loops"] < rec["expected"]:
        raise SystemExit(f"the loops stage is incomplete: {json.dumps(rec)}")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        required=True,
        choices=["seeds", "adapter", "gate", "renders", "smoke", "project", "loops"],
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shell = a.shell or ("emulator" if a.dry_run else "sandbox")
    if a.stage == "seeds":
        stage_seeds()
    elif a.stage == "adapter":
        import c2_opd_pod as OP

        if a.dry_run:
            print(">> wd adapter: checked against its bank on the pod (dry run)", flush=True)
            return
        OP.stage_adapter(a.out)
    elif a.stage == "gate":
        import c2_opd_pod as OP

        OP.stage_gate(a.out, a.dry_run)
    elif a.stage == "renders":
        if a.dry_run:
            print(
                ">> wd renders: skipped in the dry run (checked on the Mac and on the pod)",
                flush=True,
            )
            return
        stage_renders(a.tokenizer)
    elif a.stage == "smoke":
        stage_smoke(a.out, a.dry_run, shell)
    elif a.stage == "project":
        stage_project(a.out)
    else:
        stage_loops(a.out, a.dry_run, shell)


if __name__ == "__main__":
    main()
