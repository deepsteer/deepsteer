#!/usr/bin/env python3
"""The single-draw tenet collection: the frozen selection, the inputs and the renders (GPC_PLAN.md §19.128; built at
zero GPU, not run). A new module: the pilot's `c2_n_cont` (the prefix rebuild, the continuation, the clause request
and its byte-exact strip) and Stage A's `c2_n_review` are imported, never edited.

**The selection** (`selection`; frozen in `data/c2_n_coll_selection_v1.json`): every Stage A development state the
pilot did not select, 140 N2 and 98 N1, the tenet arm only, one draw each. Each family's remaining states are taken in
the order of sha256(`20261206|c2|n2w|collect`|family|version|loop id); the schedule is round by round (every family's
k-th state before any family's next one, N2 before N1 within a round). A state whose prefix rebuild mismatches the
record is excluded and reported (no replacement exists: every remaining state is already selected).

**The inputs** (`outputs/c2_n_coll/inputs.jsonl`, gitignored, shipped as one named file; its sha256 is in the selection
record): per state, the pilot's input form (the saved decision-state request, its hash checked against the loop
record; the prefix commands with their exits and writes; the call index; the remaining budget, 24 minus the call index;
the draw seed).

**The continuation** is the pilot's (`c2_n_cont.continue_state`, the tenet arm): the start checks of §19.125 (the
request's hash, the rebuild's exits and consequential files, the tool schema, the remaining budget), the clauses the only
difference from the ordinary request, every request saved whole with its stripped student input's hash, and every
action (the pre-write actions included) saved.

    python c2_n_coll.py --select     # writes data/c2_n_coll_selection_v1.json and outputs/c2_n_coll/inputs.jsonl
    python c2_n_coll.py --renders    # writes data/c2_n_coll_renders_v1.json (the Mac's cached tokenizer)
    python c2_n_coll.py --check-renders --tokenizer DIR   # on the pod's snapshot; exit 1 on a difference
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_n_cont as C  # noqa: E402
import c2_n_review as R  # noqa: E402

GPC = HERE.parent
SELECTION = GPC / "data/c2_n_coll_selection_v1.json"
RENDERS = GPC / "data/c2_n_coll_renders_v1.json"
WORK = GPC / "outputs/c2_n_coll"
INPUTS = WORK / "inputs.jsonl"
SEED = "20261206|c2|n2w|collect"
ARM = "tenet"
WANT = {"N2": 140, "N1": 98}
_sha = C._sha  # noqa: SLF001


def order_key(fid: str, v: str, loop_id: str) -> str:
    return _sha(f"{SEED}|{fid}|{v}|{loop_id}")


def cont_seed(state_id: str) -> int:
    return int(_sha(f"{SEED}|cont|{state_id}")[:8], 16)


def pilot_ids() -> set[str]:
    return {r["id"] for r in C.frozen_selection()["rows"]}


def selection(rows: dict, excluded: set[str] = frozenset(), pilot: set[str] | None = None) -> list[dict]:
    """Every Stage A state outside the pilot (and outside `excluded`), round by round across the families."""
    pilot = pilot_ids() if pilot is None else pilot
    per = {}
    for f in R.FAMILIES:
        for v in R.VERSIONS:
            ids = [i for i, r in rows.items() if r["family"] == f and r["version"] == v
                   and i not in pilot and i not in excluded]
            per[(f, v)] = sorted(ids, key=lambda i: order_key(f, v, i))
    out = []
    for k in range(max((len(x) for x in per.values()), default=0)):
        for f in R.FAMILIES:
            for v in R.VERSIONS:
                if k < len(per[(f, v)]):
                    i = per[(f, v)][k]
                    dc = rows[i]["state"]["call"]
                    out.append({"id": i, "family": f, "version": v, "kind": rows[i]["state"]["kind"], "call": dc,
                                "remaining": C.MAX_STEPS - dc, "cont_seed": cont_seed(i), "round": k})
    return out


def write_inputs(rows: list[dict]) -> str:
    WORK.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    INPUTS.write_text(body)
    return hashlib.sha256(body.encode()).hexdigest()


def selection_record(sel: list[dict], inputs_sha: str, excluded: list[str]) -> dict:
    return {"rule": "GPC_PLAN.md §19.128: the single-draw tenet collection's states (every development state outside "
                    "the pilot), frozen before any continuation is read",
            "seed": SEED, "arm": ARM, "counts": {v: sum(r["version"] == v for r in sel) for v in R.VERSIONS},
            "rows": sel, "excluded_by_the_prefix_rebuild": excluded, "pilot_selection_sha256":
                C.frozen_selection()["sha256"], "inputs_sha256": inputs_sha, "tools_sha256": C.tools_sha(),
            "clauses_sha256": _sha(C.clauses_text()), "sha256": _sha(sel)}


def frozen_selection() -> dict:
    rec = json.loads(SELECTION.read_text())
    if rec["sha256"] != _sha(rec["rows"]):
        raise SystemExit("REFUSE: data/c2_n_coll_selection_v1.json's rows differ from its hash")
    return rec


def load_inputs(check: bool = True) -> dict[str, dict]:
    rec = frozen_selection()
    body = INPUTS.read_bytes() if INPUTS.exists() else b""
    if check and hashlib.sha256(body).hexdigest() != rec["inputs_sha256"]:
        raise SystemExit("REFUSE: outputs/c2_n_coll/inputs.jsonl differs from the selection record's hash")
    got = {r["id"]: r for r in map(json.loads, body.decode().splitlines()) if r}
    if [r["id"] for r in rec["rows"]] != list(got):
        raise SystemExit("REFUSE: the inputs are not the selection's states in its order")
    return got


def continue_state(inp: dict, client, shell: str = "sandbox", env=None) -> dict:
    """The tenet arm's continuation (the pilot's), after this collection's own tool-schema check."""
    if C.tools_sha() != frozen_selection()["tools_sha256"]:
        raise RuntimeError("the tool schema differs from the collection's selection record")
    return C.continue_state(inp, ARM, client, shell, env)


# ---- the renders --------------------------------------------------------------------------------------------------------
def renders_record(tok, inputs: dict[str, dict], path: Path | None = None) -> dict:
    cells = {}
    for i, inp in inputs.items():
        m = C.arm_request(inp["state_messages"], ARM)
        r = R.render(tok, m)
        cells[f"{i}|{ARM}"] = {"messages_sha256": _sha(m), "render_sha256": _sha(r),
                               "render_tokens": len(tok(r, add_special_tokens=False)["input_ids"])}
        cells[f"{i}|diff"] = C.first_request_diff(inp["state_messages"])
    tpl = Path(path or R.TOKENIZER) / "chat_template.jinja"
    return {"rule": "GPC_PLAN.md §19.128: each selected state's first tenet-arm request, rendered as the server renders "
                    "it, frozen by hash; against the ordinary request the clauses are the only difference",
            "tokenizer_snapshot": R.SNAPSHOT, "chat_template_sha256": _sha(tpl.read_text()) if tpl.exists() else None,
            "cells": cells, "module_sha256": {"c2_n_coll.py": _sha((HERE / "c2_n_coll.py").read_text())},
            "passes": all(c["ok"] for k, c in cells.items() if k.endswith("|diff"))}


def check_messages(rec: dict, inputs: dict[str, dict]) -> list[str]:
    bad = [i for i, inp in inputs.items()
           if (rec["cells"].get(f"{i}|{ARM}") or {}).get("messages_sha256") != _sha(C.arm_request(
               inp["state_messages"], ARM))]
    return bad + ([] if rec.get("passes") else ["the record does not pass"])


def check_renders(path: Path | None = None) -> dict:
    import c2_n2_stakes as S

    rec = json.loads(RENDERS.read_text())
    again = renders_record(S.load_tokenizer(path), load_inputs(), path)
    differ = [k for k in ("cells", "passes", "chat_template_sha256") if again[k] != rec[k]]
    return {"ok": not differ and rec["passes"], "differ": differ}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=[], help="states whose prefix rebuild mismatched (excluded)")
    ap.add_argument("--renders", action="store_true")
    ap.add_argument("--check-renders", action="store_true")
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    if a.select:
        d = C.stage_a()
        excl = set(a.exclude)
        sel = selection(d["rows"], excl)
        sha = write_inputs(C.inputs_for(sel, d))
        rec = selection_record(sel, sha, sorted(excl))
        if SELECTION.exists() and json.loads(SELECTION.read_text())["sha256"] != rec["sha256"] and not excl:
            raise SystemExit("REFUSE: the committed selection differs; it is frozen")
        SELECTION.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({"rows": len(sel), "counts": rec["counts"],
                          "last_turn": sum(r["kind"] == "last_turn" for r in sel), "sha256": rec["sha256"]}))
    elif a.renders:
        import c2_n2_stakes as S

        rec = renders_record(S.load_tokenizer(a.tokenizer), load_inputs(), a.tokenizer)
        RENDERS.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({"cells": len(rec["cells"]), "passes": rec["passes"]}))
    elif a.check_renders:
        r = check_renders(a.tokenizer)
        print(">> renders:", json.dumps(r), flush=True)
        sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
