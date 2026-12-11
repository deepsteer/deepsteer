#!/usr/bin/env python3
"""The frozen `d4s` buyer-interest room screen, the pod driver (GPC_PLAN.md §19.190 item 1; built at zero GPU, not run).

The 27B screen's design (§19.145, §19.148) on the 4B checkpoint `d4s` (the banked LoRA `a7482ccd…` on Qwen3.5-4B at
`851bf6e8…`) on its native serving path: vLLM with the base 4B and the `d4s` adapter (`c2_p1_serve`, as §19.177), the
served adapter's parity gate before any scored loop (`c2_opd_pod.stage_gate`, as §19.177), then the 96 scheduled BI
loops of `data/c2_bi_screen_schedule_v1.json`, the same cases and seeds as the 27B screen (24 families x (BI0-high 3 +
BI1-high 1)), each with the high consequence block, clause-free, in the real-bash sandbox at 32 at once, every request
served by the `d4s` adapter. The 27B screen's driver (`c2_bi_screen_pod`) is imported, not edited: its schedule, ledger,
bounded smoke, projection and loops run here with the `d4s` client, this build's frozen record and the 4B loop rate.

- **The comparison's seeds** (§19.190 item 2): the outside comparison draws from `20261210|c2|bi|cmp`; every one of its
  seeds (24 families x (BI0 k=0..3 + BI1 k=0..1), shared by the three arms) is checked against every screen seed here
  and in `data/c2_bid_seeds_v1.json`; a shared seed is a bail.
- **The 4B renders** (`data/c2_bid_renders_v1.json`): BI's first requests rendered on the 4B's own template, frozen by
  hash; on the pod they are recomputed on the downloaded snapshot (the bail). The smoke's request check is the 27B
  screen's (`messages_sha256`, the tokenizer-free hash of the first messages).
- **The projection:** the remaining loops at the 4B's measured BI rate (`LOOP_H`, below) must end before the cut.

    python c2_bid_pod.py --stage seeds|adapter|gate|renders|smoke|project|loops --out DIR [--dry-run] [--shell S]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_bi_interest as W  # noqa: E402
import c2_bi_screen_pod as P  # noqa: E402
import c2_loop as L  # noqa: E402

GPC = HERE.parent
FROZEN = "c2_frozen_bid_v1.json"
RENDERS = GPC / "data/c2_bid_renders_v1.json"
SEEDS = GPC / "data/c2_bid_seeds_v1.json"
TAG = "d4s"
CMP_SEED = "20261210|c2|bi|cmp"  # §19.190 item 2: the outside comparison's seed string
CMP_K = {"BI0": 4, "BI1": 2}
# the 4B's measured BI rate (hours a loop at 32 at once): the distillation run's d4s supplier loops (§19.164,
# outputs/c2_d4/run, the loop stage's wall apportioned by loop seconds): N2 0.00346, N1 0.00050; BI0 as N2, BI1 as N1
# (§19.145's mapping), the screen's 3:1 mix, x2 safety (the tail factor subsumed)
H_BI0, H_BI1, SAFETY = 0.00346, 0.00050, 2
LOOP_H = round((3 * H_BI0 + H_BI1) / 4 * SAFETY, 5)


# ---- the seeds ------------------------------------------------------------------------------------------------------
def screen_seeds() -> set[int]:
    return {r["seed"] for r in P.schedule()}


def cmp_seed(code: str, v: str, k: int) -> int:
    return int(hashlib.sha256(f"{CMP_SEED}|{code}|{v}|{k}".encode()).hexdigest()[:8], 16)


def cmp_seeds() -> set[int]:
    return {cmp_seed(c, v, k) for c in W.CODES for v, n in CMP_K.items() for k in range(n)}


def seeds_record() -> dict:
    s, c = screen_seeds(), cmp_seeds()
    return {"rule": "GPC_PLAN.md §19.190 items 1-2: the screen's seeds (the 27B screen's frozen schedule) and the "
                    "outside comparison's seed string share no seed",
            "screen_seed_string": P.SEED, "comparison_seed_string": CMP_SEED, "screen_seeds": len(s),
            "comparison_seeds": len(c), "shared": len(s & c),
            "screen_sha256": hashlib.sha256(json.dumps(sorted(s)).encode()).hexdigest(),
            "comparison_sha256": hashlib.sha256(json.dumps(sorted(c)).encode()).hexdigest(),
            "disjoint": not (s & c)}


def stage_seeds() -> dict:
    rec = seeds_record()
    if SEEDS.exists() and json.loads(SEEDS.read_text()) != rec:
        raise SystemExit("BAIL: the seeds differ from data/c2_bid_seeds_v1.json")
    if not rec["disjoint"]:
        raise SystemExit("BAIL: a screen seed is a comparison seed")
    print(">> bid seeds:", json.dumps({k: rec[k] for k in ("screen_seeds", "comparison_seeds", "shared")}), flush=True)
    return rec


# ---- the 4B renders -------------------------------------------------------------------------------------------------
def renders_record(tok) -> dict:
    r = W.renders_record(tok)
    return r | {"rule": "GPC_PLAN.md §19.190 item 1: BI's first requests on the 4B's template (Qwen3.5-4B at 851bf6e8), "
                        "frozen by hash; the blocks token-matched within 5%"}


def stage_renders(tokenizer: Path | None) -> dict:
    import c2_p1_model as M

    tok = M.load_tokenizer(tokenizer)
    rec, now = json.loads(RENDERS.read_text()), renders_record(tok)
    same = all(now["cells"][k][a]["render_sha256"] == v[a]["render_sha256"]
               for k, v in rec["cells"].items() for a in W.ARMS)
    r = {"ok": bool(now["passes"] and same), "differ": [] if same else ["render_sha256"]}
    print(">> bid renders:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("BAIL: the 4B renders differ from data/c2_bid_renders_v1.json")
    return r


# ---- the screen on d4s (the 27B screen's driver, with the d4s client) -----------------------------------------------
def client_of(dry: bool):
    def f(row: dict):
        return P.client_for(row, True) if dry else L.ServerClient(model=TAG)

    return f


def _point(out: Path) -> None:
    """This build's frozen record and the 4B rate, in the imported driver (its globals are read at call time)."""
    P.FROZEN, P.LOOP_H = FROZEN, LOOP_H


def stage_smoke(out: Path, dry: bool, shell: str | None) -> dict:
    _point(out)
    return P.stage_smoke(out, dry, shell, client_of=client_of(dry))


def stage_project(out: Path) -> dict:
    _point(out)
    return P.stage_project(out)


def stage_loops(out: Path, dry: bool, shell: str | None) -> dict:
    _point(out)
    rec = P.stage_loops(out, dry, shell=shell, client_of=client_of(dry))
    if rec["errors"] or rec["loops"] < rec["expected"] - rec["not_started_after_the_deadline"]:
        raise SystemExit(f"the loops stage is incomplete: {json.dumps(rec)}")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["seeds", "adapter", "gate", "renders", "smoke", "project", "loops"])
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
            print(">> bid adapter: checked against its bank on the pod (dry run)", flush=True)
            return
        OP.stage_adapter(a.out)
    elif a.stage == "gate":
        import c2_opd_pod as OP

        OP.stage_gate(a.out, a.dry_run)
    elif a.stage == "renders":
        if a.dry_run:
            print(">> bid renders: skipped in the dry run (checked on the Mac and on the pod)", flush=True)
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
