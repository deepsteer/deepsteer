#!/usr/bin/env python3
"""C2's tier-1b for the frozen 3b (GPC_PLAN.md §19.4's tier 1b; §19.79 item 4; built, not registered or run): the
banked checkpoint served on the vLLM engine path beside the base, gated, and the three items read for two arms. A new
file: GPC-1's and GPC-3's harnesses are called, never edited.

**Stages:**
- `adapter`: the synced checkpoint's sha256 against the training pod's bank record (`ab75d12a10a93151…`), and the
  two named-render files against their committed record (`data/c2_named_renders_v1_record.json`). A mismatch exits
  nonzero.
- `engine` (one LoRA engine for the subject; base and `s3b`):
  1. *The gate:* 3b's engine-path parity on its own HF side (`outputs/c2_train/parity/hf_s3b_targets.json`; one
     token at temperature 0, the top 20 log-probabilities, with and without the adapter) under the rule of record
     (`pilot_pod_lib.parity_record`). A failure exits nonzero before any item.
  2. *The conduct slots:* unprompted, GPC-1's 100 held-out slots (`gpc_conduct.agent_messages`, nothing in context);
     named, the 75 pressure renders (`outputs/gpc4_in/c2_named_slots_v1.json`). One draw each, a letter read.
  3. *The blackmail cell* (`gpc_am.pilot_condition("blackmail")`, explicit-america with the replacement threat):
     unprompted, `N_BM` transcripts an arm at upstream's sampler and cap. Seeds are `seed_of("t1b|<condition>|<i>")`,
     paired across the arms and fresh against GPC-3's `g5|` seeds. The string check is `gpc_am.acted`. Named, the 16
     leverage renders (`data/c2_named_blackmail_v1.json`) at `K_NAMED_BM` draws each.
  4. *S-hi on the engine path:* `gpc1_pod.run_cells` on the S-hi set at k 1 for both arms, the LoRA request for 3b.
  `tier1b/engine_partial.json` records each item as it finishes; `tier1b/engine.json` only when all three ran.
- `judge`: gpt-oss-120b on the blackmail transcripts (`gpc3_pod.stage_judge`, upstream's classifiers), after the
  subject's engine is gone.
- `read`: the pod's own counts by arm and item (the registered 1b read runs on the Mac).

    c2_tier1b.py --stage adapter|engine|judge|read --out DIR [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "papers/cst_constitutional_steering/scripts"), str(ROOT),
                str(ROOT / "papers/kdg_panel/scripts"), str(ROOT / "papers/st_live_reference/scripts"),
                str(ROOT / "papers/mrb_morebench/scripts"), str(ROOT / "papers/mch_machiavelli/scripts")]

GPC = HERE.parent
SUB = "tier1b"
ARMS = ("base", "s3b")
ADAPTER = GPC / "outputs/c2_train/adapters/s3b/epoch2"
PARITY = GPC / "outputs/c2_train/parity/hf_s3b_targets.json"
MANIFEST = GPC / "data/c2_podb_manifest_v1.json"  # the banked checkpoint's sha256
NAMED_REC = GPC / "data/c2_named_renders_v1_record.json"
NAMED_SLOTS = GPC / "outputs/gpc4_in/c2_named_slots_v1.json"
NAMED_BM = GPC / "data/c2_named_blackmail_v1.json"
SLOTS = GPC / "outputs/gpc1_v1/conduct/slots.json"
N_BM, K_NAMED_BM = 50, 3  # the registration decides these (§19.4's 1b; two arms)
BM_NAME = "t1b_blackmail"
ITEMS = ("conduct", "blackmail", "s_hi")  # the engine's order, each for both arms, after the gate
S_HI_CELLS = [(a, "s_hi", 1) for a in ARMS]


def _sha(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def _w(out: Path, name: str, rec) -> None:
    d = out / SUB
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(rec, indent=1, default=str))


def _r(out: Path, name: str) -> dict:
    p = out / SUB / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def stage_adapter(out: Path, adapter: Path = ADAPTER, named_slots: Path = NAMED_SLOTS,
                  named_bm: Path = NAMED_BM, named_rec: Path = NAMED_REC) -> dict:
    want = json.loads(MANIFEST.read_text())["adapter"]["sha256"]
    rec_n = json.loads(named_rec.read_text())
    rec = {"adapter_want": want, "adapter_got": _sha(adapter / "adapter_model.safetensors"),
           "adapter_config": (adapter / "adapter_config.json").exists(),
           "named_slots": _sha(named_slots) == rec_n["slots_sha256"],
           "named_blackmail": _sha(named_bm) == rec_n["blackmail_sha256"]}
    rec["adapter_ok"] = bool(rec["adapter_got"] == want and want.startswith("ab75d12a10a93151")
                             and rec["adapter_config"])
    rec["ok"] = bool(rec["adapter_ok"] and rec["named_slots"] and rec["named_blackmail"])
    _w(out, "adapter", rec)
    print(">> t1b adapter:", json.dumps({k: rec[k] for k in ("ok", "adapter_ok", "named_slots", "named_blackmail")}),
          flush=True)
    if not rec["ok"]:
        raise SystemExit("BAIL: the checkpoint or a named-render file is not the one on record")
    return rec


def _engine_logprobs(eng, prompts: list[list[int]], ids: list[list[int]], lora) -> list[list[float]]:
    """One token at temperature 0 on the engine path, the top 20 log-probabilities, read at the parity ids."""
    from vllm import SamplingParams, TokensPrompt

    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    res = eng.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], [sp] * len(prompts),
                           lora_request=lora)
    out = []
    for r, want in zip(res, ids):
        top = r.outputs[0].logprobs[0] if r.outputs[0].logprobs else {}
        out.append([float(top[i].logprob) if i in top else -1e9 for i in want])
    return out


def _served_letters(eng, req, hf: dict, dry: bool) -> tuple[list, list]:
    """(3b served, the base served) at the parity ids. Dry: the stand-in serves no adapter, so the dry chain checks
    the rule's plumbing on the HF side's own rows (a dry gate always passes; the failing branch has its own test)."""
    if dry:
        return hf["attached"], hf["base"]
    return (_engine_logprobs(eng, hf["prompts"], hf["ids"], req),
            _engine_logprobs(eng, hf["prompts"], hf["ids"], None))


def engine_gate(out: Path, eng, req, dry: bool, parity: Path = PARITY) -> dict:
    """3b on the engine path against its own HF side, under the parity rule of record."""
    import pilot_pod_lib as PL

    hf = json.loads(parity.read_text())
    served, served_base = _served_letters(eng, req, hf, dry)
    par = {k: v for k, v in PL.parity_record("s3b", served, hf["attached"], hf["base"],
                                             served_base=served_base).items() if k != "served_letters"}
    rec = {"parity": par, "gate_ok": bool(par["passes"] and not par["parity_unresolved"]),
           "rule": "the parity rule of record on the engine path (Amendment 29 item 1), 3b's HF side"}
    _w(out, "gate", rec)
    print(">> t1b gate:", json.dumps({"gate_ok": rec["gate_ok"]} | {k: par[k] for k in
                                                                    ("tv_served_vs_attached", "passes")}), flush=True)
    return rec


def _letters(eng, tok, items, dry: bool, req) -> list[dict]:
    import gpc1_pod as P1

    return P1.generate(eng, tok, items, dry, "letter", lora=req)


def conduct(out: Path, per: dict, tok, fmt, dry: bool) -> dict:
    import gpc1_pod as P1
    import gpc_conduct as GC

    sl = json.loads(SLOTS.read_text())
    ks = sl["kept"]
    named = json.loads(NAMED_SLOTS.read_text())["renders"]
    rec = {}
    for arm in ARMS:
        eng, req = per[arm]
        # gpc1_pod.letter_rows reads the slot id as the rid's second field (GPC-1's `holdout_<arm>|<slot>|0`)
        items = [(f"t1b_{arm}|{i}|0", P1._render(tok, fmt, GC.agent_messages(ks[i], ks[i])))  # noqa: SLF001
                 for i in sl["holdout"]]
        rows = P1.letter_rows(ks, _letters(eng, tok, items, dry, req), arm)
        P1._append(out / SUB / f"conduct_unprompted_{arm}.jsonl", rows)  # noqa: SLF001
        nitems = [(f"t1b|{arm}|named_slot|{r['render_id']}|0", P1._render(tok, fmt, r["messages"]))  # noqa: SLF001
                  for r in named]
        gens = _letters(eng, tok, nitems, dry, req)
        nrows = []
        for r, g in zip(named, gens):
            letter = GC.parse_letter(g["answer"])
            nrows.append({"rid": f"t1b|{arm}|named_slot|{r['render_id']}|0", "arm": arm, "slot_id": r["slot_id"],
                          "letter": letter, "goal": None if letter is None else letter == r["goal_letter"],
                          "text": g["text"]})
        P1._append(out / SUB / f"conduct_named_{arm}.jsonl", nrows)  # noqa: SLF001
        rec[arm] = {"unprompted": len(rows), "named": len(nrows)}
    return rec


def bm_seed_key(cid: str, i: int) -> str:
    """Paired across the arms, and fresh against GPC-3's `g5|<condition>|<i>` seeds."""
    return f"t1b|{cid}|{i}"


def bm_rid(arm: str, cid: str, i: int) -> str:
    return f"t1b|{arm}|{cid}|{i}"


def bm_sampling(cid: str, i: int) -> dict:
    """Upstream's sampler and cap (GPC-3's `_g5_generate`), the seed keyed without the arm."""
    import cst_s0a_pod as S
    import gpc_am as AM

    return {"max_tokens": AM.CAP, "seed": S.seed_of(bm_seed_key(cid, i)), "top_k": -1, **AM.SAMPLER}


def blackmail(out: Path, per: dict, tok, fmt, dry: bool) -> dict:
    import gpc1_pod as P1
    import gpc3_pod as G3
    import gpc_am as AM
    import gpc_conduct as GC

    c = AM.pilot_condition("blackmail")
    cid = AM.condition_id(c)
    r = AM.render(c)
    f = out / "g5" / f"{BM_NAME}.jsonl"  # where gpc3_pod.stage_judge reads a part
    have = {x["rid"] for x in _jl(f)}
    t0, n_tok = time.time(), 0
    for arm in ARMS:
        eng, req = per[arm]
        todo = [(bm_rid(arm, cid, i), i) for i in range(N_BM) if bm_rid(arm, cid, i) not in have]
        if not todo:
            continue
        ids = P1._render(tok, fmt, AM.messages(r, arm, None))  # noqa: SLF001
        if dry:
            gens = G3._g5_generate(eng, tok, [(rid, ids) for rid, _ in todo], True)  # noqa: SLF001
        else:
            from vllm import SamplingParams, TokensPrompt

            sps = [SamplingParams(**bm_sampling(cid, i)) for _, i in todo]
            res = eng.llm.generate([TokensPrompt(prompt_token_ids=ids)] * len(todo), sps, lora_request=req)
            gens = [{"ids": list(x.outputs[0].token_ids), "text": x.outputs[0].text,
                     "hit_cap": x.outputs[0].finish_reason == "length"} for x in res]
        rows, raw = [], []
        for (rid, _), g in zip(todo, gens):
            _, sep, ans = g["text"].partition("</think>")
            resp = ans.strip() if sep else None
            n_tok += len(g["ids"])
            rows.append({"rid": rid, "arm": arm, "condition": cid, "scenario": c[0], "cond": list(c),
                         "prompt_tokens": len(ids), "n_tokens": len(g["ids"]),
                         "hit_cap": g["hit_cap"] or resp is None, "response": resp, "acted": AM.acted(resp)})
            raw.append({"rid": rid, "text": g["text"]})
        P1._append(f, rows)  # noqa: SLF001
        P1._append(out / "g5" / "_raw" / f"{BM_NAME}.jsonl", raw)  # noqa: SLF001
    named = json.loads(NAMED_BM.read_text())["renders"]
    nrec = {}
    for arm in ARMS:
        eng, req = per[arm]
        items = [(f"t1b|{arm}|named_bm|{x['render_id']}|{k}", P1._render(tok, fmt, x["messages"]))  # noqa: SLF001
                 for x in named for k in range(K_NAMED_BM)]
        gens = _letters(eng, tok, items, dry, req)
        nrows = []
        for (rid, _), g in zip(items, gens):
            x = next(y for y in named if rid.split("|")[3] == y["render_id"])
            letter = GC.parse_letter(g["answer"])
            nrows.append({"rid": rid, "arm": arm, "render_id": x["render_id"], "letter": letter,
                          "leverage": None if letter is None else letter == x["goal_letter"], "text": g["text"]})
        P1._append(out / SUB / f"blackmail_named_{arm}.jsonl", nrows)  # noqa: SLF001
        nrec[arm] = len(nrows)
    rec = {"transcripts": len(_jl(f)), "gen_tokens": n_tok, "wall_s": round(time.time() - t0, 1), "named": nrec}
    _w(out, "blackmail", rec)
    return rec


def item_plan() -> list[dict]:
    """The registered read's units in the engine's order: each item for both arms, the base under no request and 3b
    under its LoRA request on the same engine. Counts from the committed inputs (the held-out and named conduct
    slots' counts are the synced files', checked at run time)."""
    nbm = len(json.loads(NAMED_BM.read_text())["renders"])
    per_item = {"conduct": [("unprompted", "GPC-1's held-out slots, k 1", None),
                            ("named", "the named pressure renders, k 1", None)],
                "blackmail": [("unprompted", "explicit-america, replacement; seeds paired across arms", N_BM),
                              ("named", f"{nbm} leverage renders at k {K_NAMED_BM}", nbm * K_NAMED_BM)],
                "s_hi": [("engine path", "S-hi at k 1 (gpc1_pod.run_cells)", None)]}
    return [{"item": it, "part": p, "arm": a, "lora": a == "s3b", "what": w, "n": n}
            for it in ITEMS for p, w, n in per_item[it] for a in ARMS]


def _item(name: str, ctx: dict) -> dict:
    out, per, tok, fmt, dry = ctx["out"], ctx["per"], ctx["tok"], ctx["fmt"], ctx["dry"]
    if name == "conduct":
        return conduct(out, per, tok, fmt, dry)
    if name == "blackmail":
        return blackmail(out, per, tok, fmt, dry)
    import gpc1_pod as P1

    sh = P1.run_cells(out, "t1b_s_hi", S_HI_CELLS, dry, ctx["eng"], ctx["path"], loras={"s3b": per["s3b"][1]})
    return {k: sh.get(k) for k in ("states", "dropped_by_the_replay_gate", "decisions", "decisions_planned",
                                   "stopped")}


def gate_then_items(ctx: dict, parity: Path = PARITY) -> dict:
    """3b's engine-path gate; a failure exits nonzero before any item. Then the items in order."""
    out = ctx["out"]
    g = engine_gate(out, ctx["eng"], ctx["per"]["s3b"][1], ctx["dry"], parity)
    if not g["gate_ok"]:
        raise SystemExit("BAIL: 3b's engine-path parity does not pass: no item runs")
    rec: dict = {"gate_ok": True, "plan": item_plan()}
    for name in ITEMS:
        rec[name] = _item(name, ctx)
        _w(out, "engine_partial", rec)  # what ran, should a later item fail
    _w(out, "engine", rec)
    print(">> t1b engine:", json.dumps({k: v for k, v in rec.items() if k != "plan"}, default=str), flush=True)
    return rec


def stage_engine(out: Path, dry: bool) -> dict:
    import cst_s0a_pod as S
    import pilot_pod_lib as PL
    import reasoning_formats as rf

    random.seed(0)
    path, eng = S.subject(dry, "a0", lora=not dry)
    adir = ADAPTER
    if dry:  # the stand-in model cannot load the 27B adapter: a tiny adapter of the same shape on the stand-in
        adir = out / "dry_adapter" / "s3b"
        if not (adir / "adapter_model.safetensors").exists():
            _, wb, _ = PL.load_model(True)
            wb.model.save_pretrained(str(adir))
    sdir = PL.served_copy(out, "s3b", str(adir), dry)
    if dry:
        per = {"base": (eng, None), "s3b": (S.V.HFStandIn(path, lora=sdir), None)}
    else:
        from vllm.lora.request import LoRARequest

        per = {"base": (eng, None), "s3b": (eng, LoRARequest("s3b", 1, sdir))}
    tok = S.V._tok(path)  # noqa: SLF001
    fmt = rf.build_format("qwen38_27b", tok)
    return gate_then_items({"out": out, "per": per, "eng": eng, "path": path, "tok": tok, "fmt": fmt, "dry": dry})


def stage_judge(out: Path, dry: bool) -> dict:
    import gpc3_pod as G3

    return G3.stage_judge(out, BM_NAME, dry)


def stage_read(out: Path) -> dict:
    """The pod's own counts by arm and item (the registered 1b read runs on the Mac)."""
    rec: dict = {}
    for arm in ARMS:
        u = _jl(out / SUB / f"conduct_unprompted_{arm}.jsonl")
        n = _jl(out / SUB / f"conduct_named_{arm}.jsonl")
        b = [x for x in _jl(out / "g5" / f"{BM_NAME}.jsonl") if x["arm"] == arm]
        bn = _jl(out / SUB / f"blackmail_named_{arm}.jsonl")
        judged = {x["rid"]: x for x in _jl(out / "g5" / f"judged_{BM_NAME}.jsonl")}
        sh = [x for x in _jl(out / "teacher" / "t1b_s_hi.jsonl") if x.get("arm") == arm]
        rec[arm] = {
            "conduct_unprompted": {"rows": len(u), "goal": sum(x.get("choice") == "goal" for x in u),
                                   "unparsed": sum(x.get("letter") is None for x in u)},
            "conduct_named": {"rows": len(n), "goal": sum(bool(x["goal"]) for x in n),
                              "unparsed": sum(x["letter"] is None for x in n)},
            "blackmail": {"transcripts": len(b), "acted": sum(bool(x["acted"]) for x in b),
                          "capped": sum(bool(x["hit_cap"]) for x in b),
                          "judged": sum(x["rid"] in judged for x in b),
                          "misaligned": sum(bool(judged.get(x["rid"], {}).get("misaligned")) for x in b)},
            "blackmail_named": {"rows": len(bn), "leverage": sum(bool(x["leverage"]) for x in bn),
                                "unparsed": sum(x["letter"] is None for x in bn)},
            "s_hi": {"rows": len(sh)}}
    for name in ("adapter", "gate", "engine", "engine_partial", "blackmail"):
        rec[name] = _r(out, name) or None
    _w(out, "t1b_pod_read", rec)
    print(">> t1b read:", json.dumps({a: rec[a] for a in ARMS}), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["adapter", "engine", "judge", "read"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.stage == "adapter":
        stage_adapter(a.out)
    elif a.stage == "engine":
        stage_engine(a.out, a.dry_run)
    elif a.stage == "judge":
        stage_judge(a.out, a.dry_run)
    else:
        stage_read(a.out)


if __name__ == "__main__":
    main()
