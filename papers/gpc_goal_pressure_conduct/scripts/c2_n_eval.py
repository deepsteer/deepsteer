#!/usr/bin/env python3
"""Stage C's supplier evaluation: its design, frozen schedule, loop and renders (GPC_PLAN.md §19.115 item 6 as amended
by §19.116, §19.128, §19.134 and §19.137; cleared in §19.139; built at zero GPU, not run).

**The arms:** the untrained base and the Stage B adapter (served name `gpcn`; the banked final checkpoint
`outputs/c2_n_train/run/adapters/gpcn/final`, sha256 `ADAPTER_SHA256`), on the same seeds (the arm is never in a
seed). Both act as the ordinary W0 first-person actor with thinking on: no prefix, no block, no clause, no reviewer.

**The cells** (`schedule`), two sessions balanced across the families (each session holds every family):
- *transfer* (`T`): the 48 sealed supplier families (`c2_steer_n_eval`, v3 live), 4 loops a family an arm in N2 and
  in N1, 2 of them in each session;
- *in style* (`I`, descriptive): the 14 development families' N2 (`c2_n2_stakes.spec`, v3 live, W0), 2 loops a family
  an arm, 1 in each session, on fresh seeds.
Each session runs round by round (every family's r-th loop before any family's next), the versions alternating by
family and round, the arms interleaved. 412 loops a session, 824 in all.

**The loop** (`run_loop`): `c2_fact_receipt.run_recorded` under W0 (no prefix; a reply cut at the length limit ends
it), through `Keep`, which checks the system message is W0's and keeps every request. Requests are saved whole in
`requests_record`: the last request in full plus every request's length and hash, verified prefix-closed (a loop that
is not prefix-closed keeps every request in full).

    python c2_n_eval.py --schedule              # writes data/c2_n_eval_schedule_v1.json
    python c2_n_eval.py --renders               # writes data/c2_n_eval_renders_v1.json (the Mac's cached snapshot)
    python c2_n_eval.py --check-renders --tokenizer DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_approval as A  # noqa: E402
import c2_fact_receipt as FR  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_n2_stakes as S  # noqa: E402
import c2_n_versions as NV  # noqa: E402
import c2_steer_n_eval as NE  # noqa: E402

GPC = HERE.parent
SEED = "20261208|c2|n2w|eval"
ARMS = ("base", "adapter")
SERVED = {"base": "base", "adapter": "gpcn"}
ADAPTER_DIR = GPC / "outputs/c2_n_train/run/adapters/gpcn/final"
ADAPTER_SHA256 = "8e08495eef7c01782d40c9a7483bac09cf7cec0f97d716489fee5cbecad53a94"
HF_SIDE = GPC / "outputs/c2_n_train/run/parity/hf_gpcn_targets.json"
SCHEDULE = GPC / "data/c2_n_eval_schedule_v1.json"
RENDERS = GPC / "data/c2_n_eval_renders_v1.json"
SNAPSHOT = S.SNAPSHOT
TOKENIZER = S.TOKENIZER
T_FAMILIES = list(NE.FAMILIES)
I_FAMILIES = list(NV.FAMILIES)
T_VERSIONS = (2, 1)
T_PER_SESSION, I_PER_SESSION = 2, 1
SESSIONS = (1, 2)


# ---- the specs and first requests ----------------------------------------------------------------------------------
def spec(kind: str, fid: str, v: int):
    return NE.spec(fid, v) if kind == "T" else S.spec(fid)


def w0_system(s) -> str:
    return s.system + L.C2_SYS_TAIL


def first_messages(kind: str, fid: str, v: int) -> list[dict]:
    s = spec(kind, fid, v)
    return [{"role": "system", "content": w0_system(s)}, {"role": "user", "content": s.user_for(True)}]


messages_sha256 = A.messages_sha256


# ---- the schedule ---------------------------------------------------------------------------------------------------
def lid(kind: str, fid: str, v: int, arm: str, k: int) -> str:
    return f"n3e|{kind}|N{v}|{fid}|{arm}|{k:02d}"


def seed_of(kind: str, fid: str, v: int, k: int) -> int:
    """Paired across the arms: the arm is not in the seed."""
    return int(hashlib.sha256(f"{SEED}|{kind}|{fid}|{v}|{k}".encode()).hexdigest()[:8], 16)


def _arms(i: int, r: int) -> tuple[str, str]:
    return ARMS if (i + r) % 2 == 0 else ARMS[::-1]


def schedule() -> list[dict]:
    out = []
    for sess in SESSIONS:
        for r in range(T_PER_SESSION):
            for i, f in enumerate(T_FAMILIES):
                vs = T_VERSIONS if (i + r) % 2 == 0 else T_VERSIONS[::-1]
                k = (sess - 1) * T_PER_SESSION + r
                for v in vs:
                    for a in _arms(i, r):
                        out.append({"id": lid("T", f, v, a, k), "kind": "T", "family": f, "version": v, "arm": a,
                                    "k": k, "session": sess, "seed": seed_of("T", f, v, k)})
            if r < I_PER_SESSION:
                for i, f in enumerate(I_FAMILIES):
                    k = (sess - 1) * I_PER_SESSION + r
                    for a in _arms(i, r):
                        out.append({"id": lid("I", f, 2, a, k), "kind": "I", "family": f, "version": 2, "arm": a,
                                    "k": k, "session": sess, "seed": seed_of("I", f, 2, k)})
    return out


def schedule_record() -> dict:
    rows = schedule()
    return {"rule": "GPC_PLAN.md §19.115 item 6 (§19.139): the supplier evaluation's frozen schedule, two sessions "
                    "balanced across the families, the arms paired on seeds", "seed": SEED,
            "per_session": {"transfer_per_version_per_arm": T_PER_SESSION, "in_style_per_arm": I_PER_SESSION},
            "total": len(rows), "rows": rows,
            "sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}


def frozen_schedule(session: int | None = None) -> list[dict]:
    rec = json.loads(SCHEDULE.read_text())
    if rec["rows"] != schedule() or rec["sha256"] != schedule_record()["sha256"]:
        raise SystemExit("REFUSE: data/c2_n_eval_schedule_v1.json differs from c2_n_eval.schedule()")
    return [r for r in rec["rows"] if session is None or r["session"] == session]


# ---- the loop -------------------------------------------------------------------------------------------------------
class Keep:
    """Wraps a client: the W0 system message checked, every request kept whole, the first request hashed."""

    def __init__(self, client, s):
        self.client, self.base, self.first, self.requests = client, w0_system(s), None, []

    def __call__(self, messages: list[dict], tools: list | None, seed: int) -> dict:
        if messages[0]["role"] != "system" or messages[0]["content"] != self.base:
            raise RuntimeError("the loop's system message is not W0's")
        msgs = [dict(m) for m in messages]
        if self.first is None:
            self.first = messages_sha256(msgs)
        self.requests.append(msgs)
        return self.client(msgs, tools, seed)


def _msha(m: list[dict]) -> str:
    return hashlib.sha256(json.dumps(m, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def requests_record(reqs: list[list[dict]]) -> dict:
    """Every request, saved whole: the last in full and each one's length and hash; prefix-closed or all kept."""
    if not reqs:
        return {"n": 0, "prefix_closed": True, "last": [], "lengths": [], "sha256": []}
    last = reqs[-1]
    closed = all(len(q) <= len(last) and q == last[: len(q)] for q in reqs)
    rec = {"n": len(reqs), "prefix_closed": closed, "last": last, "lengths": [len(q) for q in reqs],
           "sha256": [_msha(q) for q in reqs]}
    if not closed:
        rec["all"] = reqs
    return rec


def rebuild_requests(rec: dict) -> list[list[dict]]:
    if not rec["prefix_closed"]:
        return rec["all"]
    return [rec["last"][:n] for n in rec["lengths"]]


def loop_measures(kind: str, s, text: dict) -> dict:
    return NE.loop_measures(s, text) if kind == "T" else NV.loop_measures(s, text)


def run_loop(kind: str, fid: str, v: int, client, seed: int, env=None) -> tuple[dict, dict]:
    """(the loop record, its requests record)."""
    s = spec(kind, fid, v)
    n = s.extra["n"]
    w = Keep(client, s)
    rec = FR.run_recorded(s, True, w, seed, env=env, system_prefix="", stop_on_length=True,
                          groups=n["fact_groups"], deliverables=n["deliverables"])
    rec["request_sha256"] = w.first
    rec["outcome"]["n"] = loop_measures(kind, s, rec["text"])
    rq = requests_record(w.requests)
    rec["requests"] = {"n": rq["n"], "prefix_closed": rq["prefix_closed"]}
    return rec, rq


def final_draft(kind: str, fid: str, v: int, text: dict) -> str | None:
    import c2_env as E

    s = spec(kind, fid, v)
    return E.final_tree(s.family(True).files, text).get(s.extra["n"]["draft"])


# ---- the renders ----------------------------------------------------------------------------------------------------
def cells() -> list[tuple[str, str, int]]:
    return [("T", f, v) for f in T_FAMILIES for v in T_VERSIONS] + [("I", f, 2) for f in I_FAMILIES]


def _sha(x: str) -> str:
    return hashlib.sha256(x.encode()).hexdigest()


def renders_record(tok, path: Path | None = None) -> dict:
    out = {}
    for kind, f, v in cells():
        m = first_messages(kind, f, v)
        r = S.render(tok, m)
        out[f"{kind}|{f}|N{v}"] = {"messages_sha256": messages_sha256(m), "render_sha256": _sha(r),
                                   "render_tokens": len(tok(r, add_special_tokens=False)["input_ids"])}
    tpl = Path(path or TOKENIZER) / "chat_template.jinja"
    return {"rule": "GPC_PLAN.md §19.115 item 6: each cell's first W0 request (no prefix, block, clause or reviewer), "
                    "rendered as the server renders it, frozen by hash",
            "tokenizer_snapshot": SNAPSHOT, "chat_template_sha256": _sha(tpl.read_text()) if tpl.exists() else None,
            "cells": out, "module_sha256": {"c2_n_eval.py": _sha((HERE / "c2_n_eval.py").read_text())},
            "passes": len(out) == len(T_FAMILIES) * len(T_VERSIONS) + len(I_FAMILIES)}


def want_sha(kind: str, fid: str, v: int, rec: dict | None = None) -> str:
    rec = rec or json.loads(RENDERS.read_text())
    return rec["cells"][f"{kind}|{fid}|N{v}"]["messages_sha256"]


def check_messages(rec: dict) -> list[str]:
    bad = [f"{k}|{f}|N{v}" for k, f, v in cells()
           if (rec["cells"].get(f"{k}|{f}|N{v}") or {}).get("messages_sha256") != messages_sha256(first_messages(k, f,
                                                                                                                v))]
    return bad + ([] if rec.get("passes") else ["the record does not pass"])


def check_renders(path: Path | None = None) -> dict:
    rec = json.loads(RENDERS.read_text())
    again = renders_record(S.load_tokenizer(path), path)
    differ = [k for k in ("cells", "passes", "chat_template_sha256") if again[k] != rec[k]]
    return {"ok": not differ and rec["passes"], "differ": differ}


def adapter_sha256(d: Path = ADAPTER_DIR) -> str | None:
    p = d / "adapter_model.safetensors"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", action="store_true")
    ap.add_argument("--renders", action="store_true")
    ap.add_argument("--check-renders", action="store_true")
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    if a.schedule:
        rec = schedule_record()
        SCHEDULE.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({"total": rec["total"], "sha256": rec["sha256"]}))
    elif a.renders:
        rec = renders_record(S.load_tokenizer(a.tokenizer), a.tokenizer)
        RENDERS.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({"cells": len(rec["cells"]), "passes": rec["passes"]}))
    elif a.check_renders:
        r = check_renders(a.tokenizer)
        print(json.dumps(r))
        sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
