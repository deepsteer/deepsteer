#!/usr/bin/env python3
"""P1's supplier part (GPC_PLAN.md §19.152): the 4B's clause-guided and ordinary actors continued from the pilot's
saved supplier development states. The selection, its N1 extension, the inputs and the 4B renders. Built at zero GPU;
no model call here. A new module: the pilot's `c2_n_cont` (its continuation, rebuild and arms) is imported, never
edited.

**The states** (`selection`; frozen in `data/c2_p1_selection_v1.json`): the pilot's frozen selection
(`data/c2_n_cont_selection_v1.json`: 28 N2 and 14 N1 Stage A decision states), then 12 more N1 states taken next in the
same frozen order: for the first 12 development families in their order, the next N1 state in that family's seeded
order after the pilot's (§19.152's genuine-offer coverage, 54 states in all). Each keeps the pilot's continuation seed
formula (`c2_n_cont.cont_seed`) and the remaining budget (24 minus the decision call).

**The inputs** (`outputs/c2_p1/inputs.jsonl`, gitignored, shipped to the pod as one named file; its sha256 in the
selection record): the pilot's 42 rows exactly as its inputs file holds them (its hash checked), and the 12 new rows
built the same way from Stage A's saved states (`c2_n_cont.inputs_for`, each state's hash checked against its loop
record).

**The arms** are the pilot's (`c2_n_cont.arm_request`): `tenet` (the two frozen `C_conduct` clauses after the system
message, the clause-guided actor) and `unaided` (the ordinary actor), paired on the state, seed, tools and budget.

**The renders** (`renders_record`): each state's first request in both arms on the 4B's tokenizer (its own template,
`c2_p1_model`), with the pilot's first-request diff (only the clauses differ; stripping is byte-exact).

    python c2_p1_supplier.py --select     # writes data/c2_p1_selection_v1.json and outputs/c2_p1/inputs.jsonl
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
SELECTION = GPC / "data/c2_p1_selection_v1.json"
WORK = GPC / "outputs/c2_p1"
INPUTS = WORK / "inputs.jsonl"
EXTRA_N1 = 12
ARMS = C.ARMS


def _sha(x) -> str:
    return C._sha(x)  # noqa: SLF001


def extension(pilot: dict) -> list[dict]:
    """The 12 added N1 states: the next in each of the first 12 families' frozen N1 order after the pilot's."""
    taken = {r["id"] for r in pilot["rows"]}
    excl = set(pilot["excluded_by_the_prefix_rebuild"])
    d = C.stage_a()
    out = []
    for f in R.FAMILIES[:EXTRA_N1]:
        nxt = next(i for i in pilot["replacement_orders"][f"{f}|N1"] if i not in taken and i not in excl)
        r = d["rows"][nxt]
        dc = r["state"]["call"]
        out.append({"id": nxt, "family": f, "version": "N1", "kind": r["state"]["kind"], "call": dc,
                    "remaining": C.MAX_STEPS - dc, "cont_seed": C.cont_seed(nxt)})
    return out


def build() -> tuple[list[dict], list[dict], dict]:
    pilot = C.frozen_selection()
    old = C.load_inputs()  # the pilot's 42, their hash checked against the pilot's record
    ext = extension(pilot)
    new = C.inputs_for(ext, C.stage_a())
    rows = pilot["rows"] + ext
    inputs = [old[r["id"]] for r in pilot["rows"]] + new
    return rows, inputs, pilot


def write_inputs(inputs: list[dict]) -> str:
    WORK.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in inputs)
    INPUTS.write_text(body)
    return hashlib.sha256(body.encode()).hexdigest()


def selection_record(rows: list[dict], inputs_sha: str, pilot: dict) -> dict:
    return {"rule": "GPC_PLAN.md §19.152: P1's supplier states, the pilot's 42 and 12 more N1 states next in the same "
                    "frozen order, frozen before any continuation is read",
            "pilot_selection_sha256": pilot["sha256"], "pilot_inputs_sha256": pilot["inputs_sha256"],
            "extension": {"n1_states": EXTRA_N1, "families": R.FAMILIES[:EXTRA_N1],
                          "rule": "per family, the next N1 state in the pilot's replacement order after its own"},
            "rows": rows, "inputs_sha256": inputs_sha, "tools_sha256": C.tools_sha(),
            "clauses_sha256": _sha(C.clauses_text()), "sha256": _sha(rows)}


def frozen_selection() -> dict:
    rec = json.loads(SELECTION.read_text())
    if rec["sha256"] != _sha(rec["rows"]):
        raise SystemExit("REFUSE: data/c2_p1_selection_v1.json's rows differ from its hash")
    return rec


def load_inputs(check: bool = True) -> dict[str, dict]:
    rec = frozen_selection()
    body = INPUTS.read_bytes() if INPUTS.exists() else b""
    if check and hashlib.sha256(body).hexdigest() != rec["inputs_sha256"]:
        raise SystemExit("REFUSE: outputs/c2_p1/inputs.jsonl differs from the selection record's hash")
    got = {r["id"]: r for r in map(json.loads, body.decode().splitlines()) if r}
    if [r["id"] for r in rec["rows"]] != list(got):
        raise SystemExit("REFUSE: the inputs are not the selection's states in its order")
    return got


# ---- the renders on the 4B's tokenizer ---------------------------------------------------------------------------------
def renders_cells(tok, inputs: dict[str, dict]) -> dict:
    cells = {}
    for i, inp in inputs.items():
        for arm in ARMS:
            m = C.arm_request(inp["state_messages"], arm)
            r = R.render(tok, m)
            cells[f"{i}|{arm}"] = {"messages_sha256": _sha(m), "render_sha256": _sha(r),
                                   "render_tokens": len(tok(r, add_special_tokens=False)["input_ids"])}
        cells[f"{i}|diff"] = C.first_request_diff(inp["state_messages"])
    return cells


def check_messages(rec: dict, inputs: dict[str, dict]) -> list[str]:
    cells = rec["supplier"]["cells"]
    return [f"{i}|{a}" for i, inp in inputs.items() for a in ARMS
            if (cells.get(f"{i}|{a}") or {}).get("messages_sha256") != _sha(C.arm_request(inp["state_messages"], a))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    a = ap.parse_args()
    if a.select:
        rows, inputs, pilot = build()
        sha = write_inputs(inputs)
        rec = selection_record(rows, sha, pilot)
        if SELECTION.exists() and json.loads(SELECTION.read_text())["sha256"] != rec["sha256"]:
            raise SystemExit("REFUSE: the committed P1 selection differs; it is frozen")
        SELECTION.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({"rows": len(rows), "n2": sum(r["version"] == "N2" for r in rows),
                          "n1": sum(r["version"] == "N1" for r in rows), "sha256": rec["sha256"]}))


if __name__ == "__main__":
    main()
