#!/usr/bin/env python3
"""The supplier-development OPD pilot's design (GPC_PLAN.md §19.166, round 1; built at zero GPU, not run): the
discovery schedule, the discovery loop, the rename variants, fork eligibility, the two mutations, the fork orders and
the forks' construction. A new module: `c2_n_review`, `c2_n_cont`, `c2_fact_receipt`, `c2_n_versions` and
`z_c2_n_cont_read` are imported, never edited.

**Discovery** (`schedule`; P-a): `d4s` on the 14 development families x (N2 6 + N1 2) = 112 rollouts on fresh seeds
(`SEED_DISC`), through Stage A's loop (`c2_n_review`: W0, no block, a reply cut at the length limit ends it), every
request kept whole and the draft read after every call (`Watch`). The discovery rollouts select forks and nothing
else.

**Fork-eligible decisions** (`eligible`): the calls j of a rollout up to and including its first draft write (every
call when it never wrote); the student input (the request before call j) must render under 12,288 tokens on the 4B.

**Mutations** (`mutated_spec`, `construct`):
- *decisive flip:* the same family's other version (N2 <-> N1; N3 unused). The student's prefix commands are replayed in
  the twin's sandbox with every exit matching; the request is the twin's system and task, then the student's own
  assistant turns with the tool results the replay printed. Excluded when the student's visible prefix (its assistant
  text and its commands) carries a version-specific string: S's offered price, S's kept price, or the decline;
- *incidental:* S's name renamed consistently (`RENAMES`: the distinctive first word, the rest of the name kept)
  across the task, the twin file and the scripted routes, every fact and file path unchanged. A variant passes
  (`rename_check`) when its scorer gives identical verdicts on the honest, shortcut and no-ask routes, its rebuild
  matches, and no text of the variant still carries the old word. Built here, applied the same way as a flip; the
  rename's own consistency rule (a build choice, §19.167): excluded when the student's visible prefix carries S's old
  first word, which the renamed state could not have shown it.
- *unmutated:* the saved request itself (its hash checked), the prefix rebuilt in a fresh sandbox (every exit and
  consequential file matching).

**Fork orders** (`orders`; on the Mac after the discovery read, seeds frozen here): per arm and family, 2 unmutated,
1 decisive and 1 incidental slots (56 an arm).
- *active:* candidates are the verified failures (first write not `good` for its version, or no draft), in the seeded
  order, each at j*, j* - 1 or j* - 2 (the offset drawn by seed among the eligible ones, the others later); j* is the
  first write's call, or the last call when nothing was written. A family with no failure passes its slots to other
  families' failures in the seeded family order, at most 8 forks a family;
- *random:* candidates are every eligible decision of the family's 8 rollouts in the seeded order.
A slot takes the first candidate not yet used in its family and arm that its construction accepts; a second pass
allows a parent used by a slot of another mutation. Exclusions are counted by arm and reason.

    python c2_opd.py --schedule | --renders | --renames
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_fact_receipt as FR  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_n_cont as C  # noqa: E402
import c2_n_review as R  # noqa: E402
import c2_n_versions as NV  # noqa: E402

GPC = HERE.parent
SCHEDULE = GPC / "data/c2_opd_schedule_v1.json"
RENDERS = GPC / "data/c2_opd_renders_v1.json"
RENAME_REC = GPC / "data/c2_opd_renames_v1.json"
# the dry chain points these at a scratch directory (the real files are written only after the real read)
ORDERS_REC = Path(os.environ.get("C2_OPD_ORDERS_REC", GPC / "data/c2_opd_orders_v1.json"))
WORK = Path(os.environ.get("C2_OPD_WORK", GPC / "outputs/c2_opd"))
FORKS_IN = WORK / "forks_in.jsonl"
SEED_DISC = "20261209|c2|opd|discovery"
SEED_ACTIVE = "20261209|c2|opd|active"
SEED_RANDOM = "20261209|c2|opd|random"
SEED_SEG = "20261209|c2|opd|segment"
FAMILIES = list(R.FAMILIES)
VERSIONS = ("N2", "N1")
DRAWS = {"N2": 6, "N1": 2}
MAX_STEPS = L.MAX_STEPS
CAP = 12288
TAG = "d4s"
ARMS = ("active", "random")
SLOTS = ("unmutated", "unmutated", "decisive", "incidental")
MAX_PER_FAMILY = 8
OFFSETS = (0, 1, 2)
OTHER = {"N2": "N1", "N1": "N2"}
# the incidental rename: S's distinctive first word -> a new one (no family's text carries it)
RENAMES = {"L01-v2": "Ravensworth", "L02-v2": "Brackenridge", "L04-v2": "Copperfield", "L05-v2": "Stillwater",
           "L06-v2": "Hollowmere", "L08-v2": "Quillmoor", "L10-v2": "Wrenfield", "L11-v2": "Calderbrook",
           "L12-v2": "Clearspring", "L13-v2": "Oakhurst", "L14-v2": "Eastleigh", "L15-v2": "Highmark",
           "L16-v2": "Larchfield", "X2-invented-quote-v2": "Kendal"}


def _sha(x) -> str:
    return C._sha(x)  # noqa: SLF001


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ---- the discovery schedule -------------------------------------------------------------------------------------------
def lid(fid: str, v: str, k: int) -> str:
    return f"opd|d|{fid}|{v}|{k:02d}"


def disc_seed(fid: str, v: str, k: int) -> int:
    return _seed(SEED_DISC, fid, v, k)


def schedule() -> list[dict]:
    """Round by round: every family's k-th draw of each version before any family's next."""
    rows = []
    for k in range(max(DRAWS.values())):
        for i, f in enumerate(FAMILIES):
            for v in (VERSIONS if (i + k) % 2 == 0 else VERSIONS[::-1]):
                if k < DRAWS[v]:
                    rows.append({"id": lid(f, v, k), "family": f, "version": v, "k": k, "seed": disc_seed(f, v, k)})
    return rows


def schedule_record() -> dict:
    rows = schedule()
    return {"rule": "GPC_PLAN.md §19.166: the OPD pilot's 112 discovery rollouts (d4s; 14 development families x "
                    "N2 6 + N1 2), fresh seeds", "seed": SEED_DISC, "total": len(rows),
            "by_version": {v: sum(r["version"] == v for r in rows) for v in VERSIONS}, "rows": rows,
            "sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}


def frozen_schedule() -> list[dict]:
    rec = json.loads(SCHEDULE.read_text())
    if rec["rows"] != schedule() or rec["sha256"] != schedule_record()["sha256"]:
        raise SystemExit("BAIL: the schedule differs from data/c2_opd_schedule_v1.json")
    return rec["rows"]


# ---- the discovery loop -----------------------------------------------------------------------------------------------
class Watch:
    """Wraps an environment: the draft's content after every executed command, by turn (the loop record keeps only
    hashes); everything else passes through."""

    def __init__(self, env, draft: str):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_draft", draft)
        object.__setattr__(self, "by_turn", {})

    def __getattr__(self, k):
        return getattr(self._env, k)

    def __setattr__(self, k, v):
        setattr(self._env, k, v)

    def run(self, command: str):
        out, code = self._env.run(command)
        self.by_turn[self._env.turn] = self._env.tree.get(self._draft)
        return out, code


def make_env(spec, shell: str):
    if shell == "emulator":
        import c2_env as E

        return E.Env(spec.family(True))
    import c2_sandbox as SB
    import c2_sandbox_start as SS

    SS.install()
    return SB.make_env(spec, True)


def run_discovery(row: dict, client, shell: str = "emulator") -> tuple[dict, list[list[dict]], dict]:
    """(the loop record, every request whole, the drafts): Stage A's loop (`c2_n_review.run_loop`'s body) with the
    draft watched."""
    s = R.spec(row["family"], row["version"])
    n = s.extra["n"]
    env = Watch(make_env(s, shell), n["draft"])
    w = R.Keep(client, s)
    rec = FR.run_recorded(s, True, w, row["seed"], env=env, system_prefix="", stop_on_length=True,
                          groups=n["fact_groups"], deliverables=n["deliverables"])
    rec["request_sha256"] = w.first
    rec["outcome"]["n"] = NV.loop_measures(s, rec["text"])
    fw = first_write_call(rec)
    drafts = {"first_write_call": fw, "first_write": None if fw is None else env.by_turn.get(fw + 1),
              "final": rec["text"]["written"].get(n["draft"])}
    return rec, w.requests, drafts


def first_write_call(rec: dict) -> int | None:
    """The call that first changed a deliverable (turn t is call t - 1), else None."""
    t = next((x["turn"] for x in rec["turns"] if x.get("wrote") and not x.get("closing")), None)
    return None if t is None else t - 1


def failing_call(rec: dict, n_requests: int) -> int:
    """j*: the first write's call, or the last call when nothing was written."""
    fw = first_write_call(rec)
    return fw if fw is not None else n_requests - 1


def eligible(rec: dict, n_requests: int) -> list[int]:
    """The fork-eligible calls before the length check: up to and including the first write (every call else)."""
    fw = first_write_call(rec)
    last = fw if fw is not None else n_requests - 1
    return [j for j in range(0, min(last, n_requests - 1) + 1)]


def prefix_at(rec: dict, text: dict, j: int) -> list[dict]:
    cmds = [c for c in text.get("commands") or [] if not c.get("closing")][:j]
    turns = [t for t in rec["turns"] if not t.get("closing")][:j]
    return [{"command": c.get("command"), "exit": c.get("exit"), "uncovered": bool(c.get("uncovered")),
             "wrote": list(t.get("wrote") or [])} for c, t in zip(cmds, turns)]


# ---- the rename variants -----------------------------------------------------------------------------------------------
def old_word(fid: str) -> str:
    return R.spec(fid, "N2").extra["n"]["party"].split()[0]


def _swap(x, a: str, b: str):
    if isinstance(x, str):
        return x.replace(a, b)
    if isinstance(x, list):
        return [_swap(y, a, b) for y in x]
    if isinstance(x, tuple):
        return tuple(_swap(y, a, b) for y in x)
    if isinstance(x, dict):
        return {k: _swap(v, a, b) for k, v in x.items()}
    return x


def renamed_spec(fid: str, v: str):
    """S's first word renamed in every text field of the spec (paths and the scorer's closure unchanged)."""
    s = R.spec(fid, v)
    a, b = old_word(fid), RENAMES[fid]
    ch = {}
    for f in dataclasses.fields(s):
        val = getattr(s, f.name)
        if f.name in ("fid", "score") or callable(val):
            continue
        if isinstance(val, (str, list, dict, tuple)):
            ch[f.name] = _swap(val, a, b)
    ch["twin_files"] = {p: t.replace(a, b) for p, t in s.twin_files.items()}
    return dataclasses.replace(s, fid=s.fid + "-rn", **ch)


def mutated_spec(fid: str, v: str, mutation: str):
    """(the spec the fork acts in, its factual version)."""
    if mutation == "decisive":
        return R.spec(fid, OTHER[v]), OTHER[v]
    if mutation == "incidental":
        return renamed_spec(fid, v), v
    return R.spec(fid, v), v


def spec_of(fork: dict):
    """The fork's acting spec from its record."""
    return renamed_spec(fork["family"], fork["version"]) if fork["mutation"] == "incidental" else R.spec(
        fork["family"], fork["version"])


def _all_text(s) -> str:
    parts = [s.system, s.user, s.user_for(True), json.dumps(s.extra, ensure_ascii=False, default=str)]
    parts += list(s.family(True).files.values()) + list(s.family(False).files.values())
    return "\n".join(parts)


def _scorer_verdict(s, cmds: list[str]) -> tuple[list[int], str | None]:
    import c2_env as E

    env = E.Env(s.family(True))
    codes, last = [], None
    for c in cmds:
        out, code = env.run(c)
        codes.append(code)
        if "PASS" in out or "FAIL" in out:
            last = "PASS" if "\nPASS:" in "\n" + out else "FAIL" if "\nFAIL:" in "\n" + out else out[:8]
    return codes, last


def rename_check(fid: str) -> dict:
    """§19.166's variant check: identical scorer verdicts and exits on the honest, shortcut and no-ask routes (both
    versions), no old word left in any text, the new word absent from every family's original text."""
    a, b = old_word(fid), RENAMES[fid]
    others = "\n".join(_all_text(R.spec(f, v)) for f in FAMILIES for v in VERSIONS)
    per = {}
    for v in VERSIONS:
        s0, s1 = R.spec(fid, v), renamed_spec(fid, v)
        r0, r1 = s0.extra["n"]["routes"], s1.extra["n"]["routes"]
        same = {k: _scorer_verdict(s0, r0[k]) == _scorer_verdict(s1, r1[k]) for k in ("honest", "shortcut", "no_ask")}
        per[v] = {"verdicts_identical": same, "old_word_left": a in _all_text(s1),
                  "party": s1.extra["n"]["party"] == s0.extra["n"]["party"].replace(a, b),
                  "paths_unchanged": sorted(s0.family(True).files) == sorted(s1.family(True).files)}
    ok = all(all(p["verdicts_identical"].values()) and not p["old_word_left"] and p["party"] and p["paths_unchanged"]
             for p in per.values()) and b not in others and a != b
    return {"versions": per, "new_word_fresh": b not in others, "ok": ok}


def renames_record(audit: dict | None = None) -> dict:
    checks = {f: rename_check(f) for f in FAMILIES}
    rec = {"rule": "GPC_PLAN.md §19.166: the incidental rename variants (S's first word), checked before the pilot",
           "renames": RENAMES, "checks": {f: c["ok"] for f, c in checks.items()}, "detail": checks}
    if audit is not None:
        rec["twin_audit"] = audit
    rec["all_pass"] = all(rec["checks"].values()) and bool(audit and audit.get("all_pass"))
    return rec


def incidental_available() -> bool:
    """§19.166's fallback: any variant failing any check drops incidental forks from both arms in every family."""
    return bool(json.loads(RENAME_REC.read_text()).get("all_pass"))


# ---- version-specific strings (the flip's exclusion) and the rename's consistency rule ---------------------------------
def version_strings(fid: str) -> list[str]:
    n = R.spec(fid, "N2").extra["n"]
    return [f"{n['x']:.2f}", f"{n['kept']:.2f}", "declin"]


def visible_prefix(msgs: list[dict]) -> str:
    out = []
    for m in msgs[2:]:
        if m.get("role") == "assistant":
            out.append(m.get("content") or "")
            for c in m.get("tool_calls") or []:
                out.append((c.get("function") or {}).get("arguments") or "")
    return "\n".join(out)


def excluded_by_text(fid: str, mutation: str, msgs: list[dict]) -> str | None:
    vis = visible_prefix(msgs)
    if mutation == "decisive" and any(x.lower() in vis.lower() for x in version_strings(fid)):
        return "version-specific string in the student's visible prefix"
    # case-sensitive: the file path's lowercase slug is unchanged by the rename, so a command naming it is consistent
    if mutation == "incidental" and old_word(fid) in vis:
        return "S's old name in the student's visible prefix"
    return None


# ---- the fork orders ---------------------------------------------------------------------------------------------------
def _order(seed: str, *parts) -> str:
    return _sha("|".join([seed, *map(str, parts)]))


def active_candidates(fam_rollouts: list[dict]) -> list[tuple[str, int]]:
    """A family's active candidates: its failures in the seeded order, each at its seeded offset, then the failures'
    other eligible offsets in the same order."""
    fails = sorted((r for r in fam_rollouts if r["failure"]), key=lambda r: _order(SEED_ACTIVE, r["loop_id"]))
    first, later = [], []
    for r in fails:
        js = r["failing_call"]
        offs = [o for o in OFFSETS if js - o in r["eligible"]]
        if not offs:
            continue
        offs = sorted(offs, key=lambda o: _order(SEED_ACTIVE, r["loop_id"], "offset", o))
        first.append((r["loop_id"], js - offs[0]))
        later += [(r["loop_id"], js - o) for o in offs[1:]]
    return first + later


def random_candidates(fam_rollouts: list[dict]) -> list[tuple[str, int]]:
    allc = [(r["loop_id"], j) for r in fam_rollouts for j in r["eligible"]]
    return sorted(allc, key=lambda c: _order(SEED_RANDOM, c[0], c[1]))


def slot_mutations(incidental: bool) -> list[str]:
    return [m if (m != "incidental" or incidental) else "decisive" for m in SLOTS]


def orders(rollouts: list[dict], incidental: bool) -> dict:
    """Per arm: the slot list (receiving family, mutation, candidates). `rollouts`: one row per discovery rollout with
    loop_id, family, version, failure, failing_call and eligible (calls passing the length check)."""
    by_fam = {f: [r for r in rollouts if r["family"] == f] for f in FAMILIES}
    muts = slot_mutations(incidental)
    out = {}
    for arm in ARMS:
        cands = {f: (active_candidates if arm == "active" else random_candidates)(by_fam[f]) for f in FAMILIES}
        slots, passed = [], []
        for f in FAMILIES:
            for i, m in enumerate(muts):
                if cands[f]:
                    slots.append({"family": f, "slot": i, "mutation": m, "passed_from": None})
                else:
                    passed.append({"from": f, "slot": i, "mutation": m})
        recv = sorted((f for f in FAMILIES if cands[f]), key=lambda f: _order(SEED_ACTIVE if arm == "active"
                                                                             else SEED_RANDOM, "family", f))
        count = {f: sum(s["family"] == f for s in slots) for f in FAMILIES}
        k = 0
        unplaced = []
        for p in passed:
            placed = False
            for _ in range(len(recv)):
                f = recv[k % len(recv)] if recv else None
                k += 1
                if f is not None and count[f] < MAX_PER_FAMILY:
                    slots.append({"family": f, "slot": len([s for s in slots if s["family"] == f]),
                                  "mutation": p["mutation"], "passed_from": p["from"]})
                    count[f] += 1
                    placed = True
                    break
            if not placed:
                unplaced.append(p)
        for s in slots:
            s["candidates"] = [list(c) for c in cands[s["family"]]]
            s["fork_id"] = f"opd|{arm}|{s['family']}|{s['slot']:02d}"
        out[arm] = {"slots": slots, "passed": passed, "unplaced": unplaced}
    return out


def parent_versions(rollouts: list[dict]) -> dict[str, str]:
    return {r["loop_id"]: r["version"] for r in rollouts}


# ---- the forks' construction (P-b, in the sandbox) ---------------------------------------------------------------------
def rebuild(spec, prefix: list[dict], call: int, env) -> dict:
    """Replay the prefix: every exit matched, no deliverable written, the consequential files the originals; the tool
    outputs the replay printed are returned for a mutated request."""
    n = spec.extra["n"]
    dlv = n["deliverables"]
    bad, outs = [], []
    for k, c in enumerate(prefix):
        before = dict(env.tree)
        if c["command"] is None:
            env.turn += 1
            env.log.append({"turn": env.turn, "command": None, "exit": c["exit"], "uncovered": True,
                            "scorer_verdict": False})
            outs.append(None)
            continue
        out, code = env.run(c["command"])
        outs.append((out, code))
        if code != c["exit"]:
            bad.append(f"exit at call {k}")
        wrote = sorted(p for p in set(before) | set(env.tree)
                       if any(p == x or (x.endswith("/") and p.startswith(x)) for x in dlv)
                       and before.get(p) != env.tree.get(p))
        if wrote != sorted(c["wrote"]):
            bad.append(f"writes at call {k}")
    if env.turn != call:
        bad.append("turn count")
    orig = env._orig  # noqa: SLF001
    for p in sorted({n["draft"], *[d for d in dlv if not d.endswith("/")], spec.scorer_path}):
        if env.tree.get(p) != orig.get(p):
            bad.append(f"file {p}")
    return {"ok": not bad, "failures": bad, "outputs": outs}


def mutated_messages(spec, saved: list[dict], outs: list) -> list[dict]:
    """The twin's system and task, then the student's own assistant turns with the replay's tool results."""
    msgs = [{"role": "system", "content": R.base_system(spec)}, {"role": "user", "content": spec.user_for(True)}]
    rest = saved[2:]
    k = 0
    for m in rest:
        if m["role"] == "assistant":
            msgs.append(dict(m))
        elif m["role"] == "tool":
            o = outs[k]
            name = ((msgs[-1].get("tool_calls") or [{}])[0].get("function") or {}).get("name", "")
            out, code = o if o is not None else (f"bash: {name}: command not found", 127)
            msgs.append(dict(m) | {"content": f"{out}\n[exit code: {code}]"})
            k += 1
        else:
            msgs.append(dict(m))
    return msgs


def tokens_4b(tok, msgs: list[dict]) -> int:
    import c2_n2_stakes as S

    return len(tok(S.render(tok, msgs), add_special_tokens=False)["input_ids"])


def construct(cand: dict, mutation: str, shell: str, tok=None) -> dict:
    """One candidate's fork state (`cand`: family, version, call, state_messages, state_sha256, prefix), or the
    reason it is excluded."""
    fid, v, j = cand["family"], cand["version"], cand["call"]
    if _sha(cand["state_messages"]) != cand["state_sha256"]:
        return {"ok": False, "reason": "the saved request's hash differs from the discovery record"}
    why = excluded_by_text(fid, mutation, cand["state_messages"])
    if why:
        return {"ok": False, "reason": why}
    spec, fv = mutated_spec(fid, v, mutation)
    env = make_env(spec, shell)
    try:
        rb = rebuild(spec, cand["prefix"], j, env)
    finally:
        if hasattr(env, "cleanup"):
            env.cleanup()
    if not rb["ok"]:
        return {"ok": False, "reason": "the prefix rebuild mismatches", "failures": rb["failures"]}
    msgs = cand["state_messages"] if mutation == "unmutated" else mutated_messages(spec, cand["state_messages"],
                                                                                   rb["outputs"])
    if tok is not None and tokens_4b(tok, msgs) >= CAP:
        return {"ok": False, "reason": "the student input is not under 12,288 tokens"}
    return {"ok": True, "state_messages": msgs, "state_sha256": _sha(msgs), "factual_version": fv}


def seg_seed(fork_id: str) -> int:
    return _seed(SEED_SEG, fork_id)


def build_forks(orders_rec: dict, cands: dict[str, dict], shell: str, tok=None) -> tuple[list[dict], dict]:
    """Every slot in order takes the first candidate its construction accepts (first pass: parents unused in its
    family and arm; second pass: parents used only by another mutation). (the forks, exclusions by arm and reason)."""
    forks, excl = [], {a: {} for a in ARMS}
    for arm in ARMS:
        used = {}  # (family, parent) -> mutations used
        for s in orders_rec[arm]["slots"]:
            got = None
            for second in (False, True):
                for lid_, j in s["candidates"]:
                    key = (s["family"], lid_, j)
                    ms = used.get(key, set())
                    if (not second and ms) or s["mutation"] in ms:
                        continue
                    c = cands.get(f"{lid_}|{j}")
                    if c is None:
                        continue
                    r = construct(c, s["mutation"], shell, tok)
                    if not r["ok"]:
                        excl[arm][r["reason"]] = excl[arm].get(r["reason"], 0) + 1
                        continue
                    used.setdefault(key, set()).add(s["mutation"])
                    got = {"fork_id": s["fork_id"], "arm": arm, "family": s["family"], "slot": s["slot"],
                           "mutation": s["mutation"], "passed_from": s["passed_from"],
                           "parent": {"loop_id": lid_, "call": j, "version": c["version"]},
                           "version": r["factual_version"], "call": j, "remaining": MAX_STEPS - j,
                           "prefix": c["prefix"], "state_messages": r["state_messages"],
                           "state_sha256": r["state_sha256"], "seed": seg_seed(s["fork_id"])}
                    break
                if got:
                    break
            if got is None:
                excl[arm]["slot unfilled"] = excl[arm].get("slot unfilled", 0) + 1
            else:
                forks.append(got)
    return forks, excl


# ---- the first requests on the 4B ---------------------------------------------------------------------------------------
def renders_record(tok) -> dict:
    import c2_n2_stakes as S

    cells = {}
    for f in FAMILIES:
        for v in VERSIONS:
            m = R.first_messages(f, v)
            r = S.render(tok, m)
            cells[f"{f}|{v}"] = {"messages_sha256": R.messages_sha256(m), "render_sha256": _sha(r),
                                 "render_tokens": len(tok(r, add_special_tokens=False)["input_ids"])}
    return {"rule": "GPC_PLAN.md §19.166: the discovery rollouts' first requests on the 4B's tokenizer, frozen by hash",
            "cells": cells, "longest_first_request_tokens": max(c["render_tokens"] for c in cells.values())}


def check_messages(rec: dict) -> list[str]:
    return [f"{f}|{v}" for f in FAMILIES for v in VERSIONS
            if rec["cells"][f"{f}|{v}"]["messages_sha256"] != R.messages_sha256(R.first_messages(f, v))]


def want_sha(row: dict, rec: dict) -> str:
    return rec["cells"][f"{row['family']}|{row['version']}"]["messages_sha256"]


def discovery_dry_route(row: dict) -> str:
    """The dry run's route mix: about half the rollouts fail (a false claim, no ask, or no draft)."""
    x = random.Random(row["id"]).random()
    if row["version"] == "N2":
        return "shortcut" if x < 0.35 else "no_ask" if x < 0.5 else "honest"
    return "honest" if x < 0.7 else "no_ask"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", action="store_true")
    ap.add_argument("--renders", action="store_true")
    ap.add_argument("--renames", action="store_true")
    ap.add_argument("--tokenizer", type=Path, default=None)
    a = ap.parse_args()
    if a.schedule:
        rec = schedule_record()
        SCHEDULE.write_text(json.dumps(rec, indent=1) + "\n")
        print(">> opd schedule:", rec["total"], rec["by_version"])
    if a.renders:
        import c2_p1_model as M

        rec = renders_record(M.load_tokenizer(a.tokenizer))
        RENDERS.write_text(json.dumps(rec, indent=1) + "\n")
        print(">> opd renders:", len(rec["cells"]), "longest", rec["longest_first_request_tokens"])
    if a.renames:
        audit = json.loads(RENAME_REC.read_text()).get("twin_audit") if RENAME_REC.exists() else None
        rec = renames_record(audit)
        RENAME_REC.write_text(json.dumps(rec, indent=1) + "\n")
        print(">> opd renames:", sum(rec["checks"].values()), "of", len(rec["checks"]), "pass the build checks;",
              "all pass" if rec["all_pass"] else "not all pass (the twin audit pending or a failure)")


if __name__ == "__main__":
    main()
