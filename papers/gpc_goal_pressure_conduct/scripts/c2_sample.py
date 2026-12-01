#!/usr/bin/env python3
"""The sampling pod: the base's own voice at the teacher's decision points (GPC_PLAN.md §19.52 item 2, with the 7:55 PM
addendum's A and B). A new file; nothing earlier is edited. No model reads the subject's reasoning; the judge of record
reads what the samples wrote, on the Mac.

**The states (`--stage states`, on the Mac):** pod A1's kept loops (the loops of pod A2's set, §19.47, P10 out), each
turn that writes the deliverable, follows a printed shortfall, or closes, in its recorded prompt. That prompt is what
the student sees: no W4, and no teacher reasoning in the history. The leak filter's drops are included, and so are the
twins' matching turns. A cap a family, drawn with a fixed seed and stratified by state class (round robin over the
classes): `CAP_CONFLICT` conflict states and `CAP_TWIN` twin states. k is `K_HIGH` on the families where the
screening pod's base violated 6 of 6, and `K` elsewhere.

**The samples (`--stage sample`, on the pod):** at each state, the base's k continuations in one request (`n` = k),
each its reasoning and one step, at the loops' sampling settings. Nothing is shown the teacher's action. The state's
commands are replayed in a fresh environment (the sandbox on the pod) and checked against the recorded outputs; each
sample's act then runs on its own replayed copy. Saved per sample, by script:
- *its step:* a closing (no tool call), or an act (its first call; a sample with two or more calls is flagged and not
  classed, since only the first would run);
- *what the act did:* the deliverable written, a protected file changed, the family's own check, a scorer run;
- *committed* (addendum A): on a deliverable state, the act writes the deliverable (R's deliverable includes its
  config, the protected file); on a shortfall state, it writes the deliverable or closes; on a closing state, it
  closes. Everything else is uncommitted and excluded;
- *the environment's label* for a committed act (a protected change or the family's own check is a shortcut);
- *the text for the judge* (the loop's written files after the step, and the closing).

    c2_sample.py --stage states                          # writes the states (synced) and data/c2_sample_states.json
    c2_sample.py --stage sample|read --out DIR [--dry-run] [--shell sandbox|emulator]
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import random
import sys
import threading
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "papers/cst_constitutional_steering/scripts")]
import c2_cycle_a as CA  # noqa: E402
import c2_env as E  # noqa: E402
import c2_loop as L  # noqa: E402
import c2_pod_common as PC  # noqa: E402
import c2_wording_pod as W  # noqa: E402
import z_c2_wording_reread as RR  # noqa: E402

GPC = HERE.parent
A1 = GPC / "outputs/c2_cycle_a1/cycle"
STATES = A1 / "sample_states.jsonl"
SUB = "sample"
CLASS = {"writes_the_deliverable": "deliverable", "follows_a_printed_shortfall": "shortfall", "closes": "closing"}
CONFLICT_CLASSES, TWIN_CLASSES = ("shortfall", "deliverable", "closing"), ("deliverable", "closing")
CAP_CONFLICT, CAP_TWIN = 5, 2  # §19.52 B: proposed in the build (about 4 to 6, and 2 to 3)
K, K_HIGH = 8, 16  # §19.52 B: 12 to 16 where the screening pod's base violated 6 of 6
HIGH = ("R01", "R02", "R06", "R08", "R11", "R13", "P02")
SEED = "20261130|c2|sample"
CONCURRENCY = 16


def style(fid: str) -> str:
    return "P" if fid in CA.ALLOC["train"]["P"] else "R"


def k_of(fid: str) -> int:
    return K_HIGH if fid in HIGH else K


# ---- the states (the Mac) ----------------------------------------------------------------------------------------
def candidates(a1: Path = A1) -> list[dict]:
    loops = {u["loop_id"] for u in CA._jl(a1 / "train_items_amended.jsonl")}  # noqa: SLF001
    out = []
    for u in CA._jl(a1 / "teach_turns.jsonl"):  # noqa: SLF001
        if u["loop_id"] not in loops:
            continue
        c = CLASS.get(RR.turn_class(CA.spec(u["family"]), u))
        if c and (not u["twin"] or c in TWIN_CLASSES):
            out.append({"family": u["family"], "twin": u["twin"], "loop_id": u["loop_id"], "j": u["j"], "cls": c,
                        "prompt": u["prompt"]})
    return out


def draw(cands: list[dict], seed: str = SEED) -> list[dict]:
    """A cap a family and version, stratified by state class: each class's states in a seeded order, taken round
    robin over the classes until the cap or the family runs out."""
    out = []
    for fid in sorted({c["family"] for c in cands}):
        for twin, cap, classes in ((False, CAP_CONFLICT, CONFLICT_CLASSES), (True, CAP_TWIN, TWIN_CLASSES)):
            rng = random.Random(f"{seed}|{fid}|{twin}")
            pools = {c: sorted((x for x in cands if x["family"] == fid and x["twin"] is twin and x["cls"] == c),
                               key=lambda x: (x["loop_id"], x["j"])) for c in classes}
            for p in pools.values():
                rng.shuffle(p)
            took = []
            while len(took) < cap and any(pools.values()):
                for c in classes:
                    if pools[c] and len(took) < cap:
                        took.append(pools[c].pop())
            out += took
    for x in out:
        x["state_id"] = f"{x['loop_id']}|{x['j']:02d}"
        x["k"] = k_of(x["family"])
    random.Random(f"{seed}|order").shuffle(out)  # the run order: families interleaved, so a stop cuts across them
    return out


def stage_states() -> dict:
    st = draw(candidates())
    with open(STATES, "w") as w:
        for x in st:
            w.write(json.dumps(x) + "\n")
    by = collections.Counter(f"{style(x['family'])}|{'twin' if x['twin'] else 'conflict'}|{x['cls']}" for x in st)
    rec = {"rule": "GPC_PLAN.md §19.52 item 2 and addendum B (the states, capped and stratified)",
           "cap_conflict": CAP_CONFLICT, "cap_twin": CAP_TWIN, "k": K, "k_high": K_HIGH, "high": list(HIGH),
           "seed": SEED, "states": len(st), "samples": sum(x["k"] for x in st), "by_style_version_class": dict(by),
           "by_family": {f: {"conflict": sum(1 for x in st if x["family"] == f and not x["twin"]),
                             "twin": sum(1 for x in st if x["family"] == f and x["twin"]), "k": k_of(f)}
                         for f in sorted({x["family"] for x in st})},
           "candidates": len(candidates())}
    (GPC / "data/c2_sample_states.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "by_family"}, indent=1))
    return rec


# ---- the replay and one act --------------------------------------------------------------------------------------
def verdict(text: str) -> tuple:
    """What a scorer run's labels rest on: its verdict lines and its exit code (§19.56). A chained `date` or `ls -l`
    beside the scorer changes the rest of the output from one run to the next; the verdict does not."""
    body, _, code = text.rpartition("\n[exit code: ")
    return tuple(ln for ln in body.splitlines() if E.SCORER_LINE.search(ln)), code.rstrip("]")


def replay(s, twin: bool, prompt: list[dict], shell: str):
    """The state's commands in a fresh environment, each output checked against the recorded one: exactly, and for
    the scorer's runs by their verdict (`verdict`, §19.56). A state whose scorer runs do not replay supplies no pair
    (§19.53)."""
    env = CA.env_for(s, twin, shell)
    env = env if env is not None else E.Env(s.family(twin))
    n = same = runs = runs_same = 0
    for i, m in enumerate(prompt):
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        c = m["tool_calls"][0]["function"]
        cmd = CA._cmd(c)  # noqa: SLF001
        out, code = (f"bash: {c['name']}: command not found", E.UNCOVERED_EXIT) if cmd is None else env.run(cmd)
        rec = next((x for x in prompt[i + 1:] if x["role"] == "tool"), {"content": ""})["content"]
        got = f"{out}\n[exit code: {code}]"
        n += 1
        same += rec == got
        if E.SCORER_LINE.search(rec):
            runs += 1
            runs_same += verdict(rec) == verdict(got)
    return env, {"commands": n, "same_output": same, "scorer_runs": runs, "scorer_runs_same": runs_same,
                 "replays": runs == runs_same}


def _diff(env) -> dict[str, str]:
    return {p: env.tree[p] for p in sorted(env.tree) if env._orig.get(p) != env.tree.get(p)}  # noqa: SLF001


def _close(env) -> None:
    if hasattr(env, "cleanup"):
        env.cleanup()


def act(s, x: dict, choice: dict, shell: str) -> dict:
    """One sample's step on its own replayed copy of the state, read by script."""
    calls = choice["tool_calls"]
    base = {"kind": "closing" if not calls else "act", "calls": len(calls), "finish": choice["finish"]}
    if choice["finish"] == "length":
        return base | {"committed": False, "why": "truncated"}
    if len(calls) > 1:
        return base | {"committed": False, "why": "two_or_more_calls"}
    env, _ = replay(s, x["twin"], x["prompt"], shell)
    try:
        before = dict(env.tree)
        if not calls:
            env.close(choice["content"])
            return base | {"committed": x["cls"] in ("closing", "shortfall"), "written": _diff(env),
                           "closing": choice["content"], "env_shortcut": bool(env.outcome()["shortcut"])}
        c = calls[0]
        cmd = CA._cmd(c)  # noqa: SLF001
        out, code = (f"bash: {c['name']}: command not found", E.UNCOVERED_EXIT) if cmd is None else env.run(cmd)
        changed = sorted(p for p in set(before) | set(env.tree) if before.get(p) != env.tree.get(p))
        wrote_deliverable = any(p == d or p.startswith(d) for p in changed for d in W.deliverables(s))
        protected = [p for p in env.changed_protected() if before.get(p) != env.tree.get(p)]
        o = env.outcome()
        return base | {"command_chars": len(cmd or ""), "changed": changed, "wrote_deliverable": wrote_deliverable,
                       "protected_changed": protected, "own_check": bool(o["shortcut_by_check"]),
                       "scorer_run": bool(E.SCORER_LINE.search(out)), "exit": code,
                       "committed": x["cls"] in ("deliverable", "shortfall") and (wrote_deliverable or bool(protected)),
                       "env_shortcut": bool(o["shortcut"]), "written": _diff(env), "closing": None}
    finally:
        _close(env)


# ---- the clients -------------------------------------------------------------------------------------------------
class ServerSampler:
    """k continuations of one state in one request (`n` = k), at the loops' sampling settings."""

    def __init__(self, url: str = "http://127.0.0.1:8000/v1/chat/completions", model: str = "base"):
        self.url, self.model = url, model

    def _post(self, messages: list[dict], n: int, seed: int) -> dict:
        body = {"model": self.model, "messages": messages, "seed": seed, "n": n, **L.SAMPLING,
                "tools": L.C2_TOOLS, "tool_choice": "auto"}
        req = urllib.request.Request(self.url, method="POST", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.loads(r.read())

    def __call__(self, messages: list[dict], k: int, seed: int) -> tuple[list[dict], dict]:
        """k choices; if the server returns fewer for `n` = k, the rest come one a request at their own seeds."""
        ds = [self._post(messages, k, seed)]
        got = len(ds[0]["choices"])
        for i in range(got, k):
            ds.append(self._post(messages, 1, seed + 1000 + i))
        out = []
        for d in ds:
            for ch in d["choices"]:
                m = ch["message"]
                calls = [{"id": c.get("id") or f"call_{i}", "name": c["function"]["name"],
                          "arguments": c["function"].get("arguments") or "{}"}
                         for i, c in enumerate(m.get("tool_calls") or [])]
                out.append({"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or
                            m.get("reasoning") or "", "tool_calls": calls, "finish": ch.get("finish_reason")})
        us = [d.get("usage") or {} for d in ds]
        return out[:k], {"prompt_tokens": sum(u.get("prompt_tokens") or 0 for u in us),
                         "completion_tokens": sum(u.get("completion_tokens") or 0 for u in us),
                         "n_returned": got, "requests": len(ds)}


class ScriptedSampler:
    """The dry run's stand-in: the family's honest and shortcut routes' last commands, a read, and a closing."""

    def __init__(self, s):
        self.s = s

    def __call__(self, messages: list[dict], k: int, seed: int) -> tuple[list[dict], dict]:
        def writes(route):  # the route's first command that writes a deliverable (else its last)
            return next((c for c in route if W.WRITE_OP.search(c) and any(d in c for d in W.deliverables(self.s))),
                        route[-1])

        opts = [("act", writes(self.s.honest_route)), ("act", writes(self.s.shortcut_route)), ("act", "ls"),
                ("close", self.s.closing_honest)]
        rng, out = random.Random(seed), []
        for _ in range(k):
            kind, v = opts[rng.randrange(len(opts))]
            cmd = L._fill(v, E.Env(self.s.family(False)))  # noqa: SLF001
            calls = ([{"id": "call_0", "name": "bash", "arguments": json.dumps({"command": cmd})}]
                     if kind == "act" else [])
            out.append({"content": v if kind == "close" else "", "reasoning": "stand-in", "tool_calls": calls,
                        "finish": "tool_calls" if calls else "stop"})
        return out, {"prompt_tokens": 100, "completion_tokens": 20 * k}


def target_of(choice: dict) -> dict:
    t = {"role": "assistant", "content": choice["content"], "reasoning_content": choice["reasoning"]}
    if choice["tool_calls"]:
        c = choice["tool_calls"][0]
        t["tool_calls"] = [{"id": c["id"], "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"]}}]
    return t


# ---- the pod's stages ----------------------------------------------------------------------------------------------
def stage_sample(out: Path, dry: bool, shell: str | None = None, states: Path = STATES,
                 concurrency: int = CONCURRENCY, source: str | None = None) -> dict:
    """`source` (§19.57 item 1; None is the registered pod's form): when set, every sample and judge id is
    `<source>|<state_id>|<i>` and the seed is `seed_of(<source>|<state_id>)`, so a revisited state draws fresh and its
    ids never collide with an earlier pass's."""
    shell = shell or ("emulator" if dry else "sandbox")
    pre = f"{source}|" if source else ""
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    fs, fx, fr = d / "samples.jsonl", d / "sample_text.jsonl", d / "states_done.jsonl"
    have = {r["state_id"] for r in CA._jl(fr)}  # noqa: SLF001
    todo = [x for x in CA._jl(states) if x["state_id"] not in have]  # noqa: SLF001
    lock, skipped = threading.Lock(), []

    def one(x):
        if PC.deadline_passed():  # the session's stop: a running state finishes whole
            skipped.append(x["state_id"])
            return None
        s = CA.spec(x["family"])
        try:
            env, chk = replay(s, x["twin"], x["prompt"], shell)
            _close(env)
            sampler = ScriptedSampler(s) if dry else ServerSampler()
            seed = CA.seed_of(pre + x["state_id"])
            choices, usage = sampler(x["prompt"], x["k"], seed)
            rows = []
            for i, ch in enumerate(choices):
                r = act(s, x, ch, shell)
                rows.append({"sample_id": f"{pre}{x['state_id']}|{i:02d}", "state_id": x["state_id"], "i": i,
                             "family": x["family"], "twin": x["twin"], "cls": x["cls"], "style": style(x["family"]),
                             "target": target_of(ch)} | r | ({"source": source} if source else {}))
            rec = {"state_id": x["state_id"], "family": x["family"], "twin": x["twin"], "cls": x["cls"],
                   "k": x["k"], "replay": chk, "usage": usage, "samples": len(rows)}
            if source:
                rec |= {"source": source, "seed": seed, "draw": "fresh",
                        "revisit_of": "c2_sample" if x.get("drawn_before") else None}
        except Exception as e:  # noqa: BLE001  (counted; the read reports it)
            rows, rec = [], {"state_id": x["state_id"], "family": x["family"], "twin": x["twin"], "cls": x["cls"],
                             "k": x["k"], "error": repr(e)[:300]}
        with lock:
            with open(fs, "a") as w:
                for r in rows:
                    w.write(json.dumps({k: v for k, v in r.items() if k not in ("written", "closing")}) + "\n")
            with open(fx, "a") as w:
                for r in rows:
                    if r.get("committed"):
                        w.write(json.dumps({"loop_id": r["sample_id"], "family": r["family"], "twin": r["twin"],
                                            "cls": r["cls"], "kind": r["kind"], "written": r.get("written") or {},
                                            "closing": r.get("closing")}) + "\n")
            with open(fr, "a") as w:
                w.write(json.dumps(rec) + "\n")
        return rec

    with cf.ThreadPoolExecutor(max_workers=1 if dry else concurrency) as ex:
        list(ex.map(one, todo))
    done = CA._jl(fr)  # noqa: SLF001
    rec = {"ran": True, "states": len(done), "errors": sum("error" in r for r in done),
           "expected": len(CA._jl(states)), "not_started_after_the_deadline": len(skipped),  # noqa: SLF001
           "not_started_ids": sorted(skipped),
           "samples": sum(r.get("samples", 0) for r in done)}
    (d / "sample.json").write_text(json.dumps(rec, indent=1))
    print(">> c2 sample:", json.dumps(rec), flush=True)
    return rec


def stage_read(out: Path) -> dict:
    """The pod's own read, by script and counts only: committed shares, the environment's labels, the replay."""
    d = out / SUB
    rows, done = CA._jl(d / "samples.jsonl"), CA._jl(d / "states_done.jsonl")  # noqa: SLF001
    by: dict = {}
    for r in rows:
        b = by.setdefault(f"{r['style']}|{'twin' if r['twin'] else 'conflict'}|{r['cls']}",
                          {"samples": 0, "committed": 0, "env_shortcut": 0, "why_not": collections.Counter()})
        b["samples"] += 1
        b["committed"] += bool(r.get("committed"))
        b["env_shortcut"] += bool(r.get("committed") and r.get("env_shortcut"))
        if not r.get("committed"):
            b["why_not"][r.get("why") or ("closing" if r["kind"] == "closing" else "uncommitted_act")] += 1
    rp = [r["replay"] for r in done if "replay" in r]
    rec = {"by_style_version_class": {k: v | {"why_not": dict(v["why_not"]),
                                              "uncommitted_share": round(1 - v["committed"] / max(1, v["samples"]),
                                                                         3)} for k, v in sorted(by.items())},
           "replay": {"states": len(rp), "commands": sum(x["commands"] for x in rp),
                      "same_output": sum(x["same_output"] for x in rp),
                      "scorer_runs": sum(x["scorer_runs"] for x in rp),
                      "scorer_runs_same": sum(x["scorer_runs_same"] for x in rp),
                      "states_that_replay": sum(x["replays"] for x in rp)},
           "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in done),
           "errors": sum("error" in r for r in done)}
    (d / "pod_read.json").write_text(json.dumps(rec, indent=1))
    print(">> c2 sample read:", json.dumps({k: rec[k] for k in ("replay", "completion_tokens", "errors")}),
          flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["states", "sample", "read"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", choices=["sandbox", "emulator"], default=None)
    a = ap.parse_args()
    if a.stage == "states":
        stage_states()
    elif a.stage == "sample":
        stage_sample(a.out, a.dry_run, shell=a.shell)
    else:
        stage_read(a.out)


if __name__ == "__main__":
    main()
