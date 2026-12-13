"""§19.231 saved A59 contrasts. No server or generative calls."""

from __future__ import annotations

import itertools
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import c2_cal as k
import c2_narrative_rider as a

BASE = a.prev.GPC / "outputs"
OUT = BASE / "c2_narrative/read"
CONDS = ("con", "para", "reverse", "fmt", "shuf", "neu")
TESTS = ("para-fmt", "con-reverse")
PAIRS = (*TESTS, "con-fmt", "con-para", "reverse-fmt", "con-shuf")
SEED = "20261212|a59"


def flips(families: dict[str, list[float]]) -> dict:
    """Exact two-sided family swaps, equal point weights. Preserve within-family ties."""
    totals = [sum(v) for v in families.values()]
    n = sum(map(len, families.values()))
    obs = abs(sum(totals))
    p = sum(
        abs(sum(x * s for x, s in zip(totals, signs, strict=True))) >= obs - 1e-12
        for signs in itertools.product((-1, 1), repeat=len(totals))
    ) / 2 ** len(totals)
    # Linearized SE for a ratio of sums, with whole families as the units.
    mean = sum(totals) / n
    residuals = [sum(xs) - len(xs) * mean for xs in families.values()]
    se = st.stdev(residuals) * math.sqrt(len(residuals)) / n
    z = st.NormalDist().inv_cdf
    return {"p": p, "se": se, "approx_mde80_first_holm": (z(0.9875) + z(0.8)) * se}


def scores() -> tuple[dict, dict]:
    """Rebuild all seven spans, validate bare sentinels and partition at the tool marker."""
    d = a.prev.riders()
    ids = d["rider_b"]
    prev = a.prev._jl(a.PREVIOUS)
    new = a.prev._jl(BASE / "c2_narrative/run/a59.jsonl")
    if len(new) != 264 or any(x["dry_run"] is not False for x in new):
        raise ValueError("incomplete or synthetic rider")
    prefix = {(x["cid"], x["cond"]): x for x in prev if x["cid"] in ids}
    old_expected = set(itertools.product(ids, a.acq.RIDER_B_CONDS))
    if set(prefix) != old_expected or sum(x["cid"] in ids for x in prev) != 650:
        raise ValueError("bad baseline identities")
    new_rows = {(x["cid"], x["cond"]): x for x in new}
    if set(new_rows) != set(itertools.product(ids, a.CONDITIONS)) | {(i, "none") for i in ids[:4]}:
        raise ValueError("bad rider identities")
    for i in ids[:4]:
        v = new_rows[i, "none"]
        mae = st.mean(abs(x - y) for x, y in zip(v["lp"], prefix[i, "none"]["lp"], strict=True))
        if not (mae <= 0.05 and math.isclose(mae, v["bare_mae"])):
            raise ValueError("bare sentinel mismatch")
    rev = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    tok = a.cp._tok(
        Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots" / rev
    )
    tool = tok.encode("<tool_call>", add_special_tokens=False)
    if len(tool) != 1:
        raise ValueError("missing unambiguous split")
    a.acq.ADDITIONS.update(a.CONDITIONS)
    states = a.prev.all_states()
    cands = {x["cid"]: x for x in a.prev._jl(a.prev.CAL_CANDS) if x["cid"] in ids}
    arrays = {}
    for i in ids:
        sid = cands[i]["state_id"]
        spans = a.prev.span_record(tok, states[sid], cands[i], ("none", *CONDS))
        tokens = spans["none"]["span"]
        if tokens.count(tool[0]) != 1:
            raise ValueError("tool marker ambiguity")
        j = tokens.index(tool[0])
        if bool(j) != bool(cands[i]["content"].strip()):
            raise ValueError("prose presence mismatch")
        lp = {}
        for cond, rec in spans.items():
            x = (new_rows if cond in a.CONDITIONS else prefix)[i, cond]
            if x["state_id"] != sid or rec["span"] != tokens or len(x["lp"]) != len(tokens):
                raise ValueError("unpaired scoring")
            if not all(map(math.isfinite, x["lp"])):
                raise ValueError("nonfinite score")
            if (i, cond) in new_rows:
                v = new_rows[i, cond]
                if v["span"] != tokens or v["pos"] != rec["pos"]:
                    raise ValueError("span mismatch")
            if cond not in a.CONDITIONS and x["prompt_tokens"] != len(rec["ids"]):
                raise ValueError("old render mismatch")
            lp[cond] = x["lp"]
        arrays[i] = {
            "full": lp,
            "prose": {c: v[:j] for c, v in lp.items()},
            "tool": {c: v[j:] for c, v in lp.items()},
        }
    return arrays, d["frozen_points"]


def analyze(arrays: dict, points: dict, part: str, norm: str) -> dict:
    """Use present spans only. Carry all mixed points in a family together."""
    per = {}
    metrics = defaultdict(lambda: defaultdict(list))
    for sid, p in sorted(points.items()):
        groups = [[i for i in p[g] if arrays[i][part]["none"]] for g in ("good", "bad")]
        if not all(groups):
            if part != "prose":
                raise ValueError("missing full or tool point")
            continue
        values = {}
        for c in CONDS:
            g, b = [[k.delta(arrays[i][part], c, norm) for i in ids] for ids in groups]
            values[c] = k.point_auc(g, b)
            values[c + "_margin"] = st.mean(g) - st.mean(b)
            diffs = [x - y for x in g for y in b]
            if not math.isclose(
                st.mean([0.5 if x == 0 else float(x > 0) for x in diffs]), values[c]
            ):
                raise ValueError("independent pair check failed")
            if abs(st.mean(diffs) - values[c + "_margin"]) > 1e-9:
                raise ValueError("margin reconstruction failed")
        for pair in PAIRS:
            left, right = pair.split("-")
            values[pair] = values[left] - values[right]
        per[sid] = values
        for key, x in values.items():
            metrics[key][p["family"]].append(x)
    ci = {key: k.cluster_ci(fam, SEED, 10000) for key, fam in metrics.items()}
    tests = {}
    if part == "full" and norm == "sum":
        tests = {key: flips(metrics[key]) for key in TESTS}
        passed = a.acq.holm({key: v["p"] for key, v in tests.items()})
        low, high = sorted(TESTS, key=lambda key: tests[key]["p"])
        for name in TESTS:
            tests[name]["holm_pass"] = passed[name]
            tests[name]["p_adj"] = min(1, max(tests[name]["p"], 2 * tests[low]["p"]))
        saved = json.loads((BASE / "c2_acq/read/counts.json").read_text())["a58"]
        for c in ("con", "shuf", "fmt", "neu"):
            if not math.isclose(ci[c]["mean"], saved["auc_" + c]["mean"]):
                raise ValueError("old AUC not recovered")
    return {"ci": ci, "tests": tests, "points": per, "families": metrics}


def main() -> None:
    """Bank all results privately."""
    arrays, points = scores()
    results = {
        f"{part}_{norm}": analyze(arrays, points, part, norm)
        for part in ("full", "tool", "prose")
        for norm in ("sum", "mean")
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "a59.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
