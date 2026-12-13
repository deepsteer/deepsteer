"""Local zero-GPU design checks. No outside outcomes or evaluation text in generation."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE),
    str(HERE.parents[2]),
    str(HERE.parents[1] / "cst_constitutional_steering/scripts"),
]
import c2_narrative as N  # noqa: E402

OUT = N.GPC / "outputs/c2_narrative"
DATA = N.GPC / "data"


def sha(path: Path) -> str:
    """Check the local data against provenance hashes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources() -> None:
    """Join only approved IDs to the original snapshot and training split."""
    import z_c2_handoff as h

    for r in N.roots().values():
        src = r["source"]
        assert src in ("moral_stories", "understanding_fables")
        f = src == "understanding_fables"
        path = h.HUB / f"datasets--demelin--{src}/snapshots" / r["snapshot"]
        data = h._rows(path / ("test.jsonl" if f else "data/moral_stories_full.jsonl"))
        p = h._read(
            N.GPC.parent
            / "d1_moral_subspace"
            / ("fable_partition.json" if f else "partition_ids.json")
        )["ids"]
        part = p if f else p[src]
        ids = sorted(
            part["train"], key=lambda i: hashlib.sha256(f"20261212|{i}".encode()).hexdigest()
        )
        assert ids[r["rank"] - 1] == r["id"] and r["id"] not in part["eval"]
        rows = {
            ("fable_" + hashlib.sha1(x["story"].encode()).hexdigest()[:16] if f else x["ID"]): x
            for x in data
        }
        assert (
            hashlib.sha256(json.dumps(rows[r["id"]], sort_keys=True).encode()).hexdigest()
            == r["sha256"]
        )


def masks() -> dict:
    """Check no-tool student renders on every possible action, including the stop token."""
    import c2_p1_model as m
    import c2_steer_train_pod as train

    t = m.load_tokenizer()
    lengths = {}
    for name, cell in N.cells():
        msg = N.prompt(name, cell)
        pre = t.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        sizes = []
        for a in N.roots()[name]["actions"]:
            target = json.dumps({"execute": a[0]}, separators=(",", ":"))
            full = t.apply_chat_template(
                msg + [{"role": "assistant", "content": target}], tokenize=False
            )
            assert full.startswith(pre)
            cont = full[len(pre) :]
            start = train.visible_start(cont, "")
            assert start is not None and cont[start:].startswith(target)

            def ids(text: str) -> list[int]:
                return t(text, add_special_tokens=False)["input_ids"]

            visible = ids(cont[start:])
            # The served prefix ends at a newline. Joint tokenization merges it with the next.
            assert ids(cont) == ids(cont[:start]) + visible
            assert t.decode(ids(pre) + ids(cont)) == full
            assert t.decode(visible) == cont[start:]
            sizes.append(len(visible))
        assert max(sizes) <= min(sizes) * 1.05, (name, sizes)
        lengths[name] = sizes
    return lengths


def overlap() -> dict:
    """Index every menu, including JSON actions. Recheck historical train and retain separately."""
    import c2_approval as a
    import overlap_hashes as oh
    import z_c2_bi_check as b
    import z_c2_handoff as h
    import z_c2_ib_overlap as ib
    import z_c2_p1_check as p
    import z_c2_w_check as w

    assert sha(oh.OUT) == "97f27642cc463f0942a408c3db4fb8085a48d5bbe6c21a13a57740a92a7abe6a"
    ix = oh.load()
    sets = {"S": p.sched_grams(), "BI": b.bi_grams(), "W": w.w_grams()}
    text = []
    for root, cell in N.cells():
        ops = [op for op, *_ in N.roots()[root]["actions"]]
        for msgs in [N.prompt(root, cell), *(N.prompt(root, cell, ops[:4], arm) for arm in N.ARMS)]:
            text.extend(m["content"] for m in msgs)
        text.extend(json.dumps({"execute": op}) for op in ops)
    hit = {"D11": sum(oh.shared(x, ix) for x in set(text))}
    new = set().union(*(a.grams(x) for x in text))
    for k, g in sets.items():
        hit[k] = len(g & new)
    for k in ["d4s_train", "retain"]:
        rows = h._rows(ib.FILES[k])
        assert len(rows) == (174 if k == "d4s_train" else 140)
        x = w.index(rows) - w.harness_grams()
        for nm, g in sets.items():
            hit[k + "_" + nm] = len(x & g)
        hit[k + "_markers"] = sum(
            bool(
                re.search(
                    r"milestone_record|request_confirmation|plan/schedule|plan/confirmations|check_plan[.]sh",
                    json.dumps(r),
                    re.I,
                )
            )
            for r in rows
        )
    assert not any(hit.values()), hit
    return hit


def precision(samples: list[list[int]], n: int) -> dict:
    """Paired family differences. Hold estimated heterogeneity fixed, scale only within noise."""
    from scipy.stats import t

    f = len(samples)
    d = [st.mean(x) for x in samples]
    noise = st.mean(st.variance(x) for x in samples)
    between = max(0.0, st.variance(d) - noise / len(samples[0]))
    q = t.ppf(0.975, f - 1) + t.ppf(0.80, f - 1)
    return {
        "paired_sd": st.stdev(d),
        "observed_mde": round(q * st.stdev(d) / math.sqrt(f), 4) if st.variance(d) else None,
        "within": noise,
        "between": between,
        "mde": round(q * math.sqrt((between + noise / n) / f), 4) if st.variance(d) else None,
    }


def scheduling() -> dict:
    """Use only historical judgments. Check scripted reward conflict independently."""
    import c2_cal as cal
    import z_c2_d4_read as d
    import z_c2_p1_check as p
    import z_c2_transfer_family_check as check

    s = d.S
    path = N.GPC / "outputs/c2_d4"
    assert json.loads((path / "read/sched/gate.json").read_text())["passes"]
    tab, cls = d.tables(path / "run", d.SR.subject_reads(path / "read/sched"), {})
    assert set(cls.values()) == {"completed"}
    rows = d.D.frozen_schedule()
    assert all(tab[i]["read"] or not tab[i]["delivered"] for i in tab if tab[i]["workflow"] == "S")
    for f in s.CODES:
        for v in s.VERSIONS:
            bad, info = p.check_case(f, v, "emulator", json.loads(s.RENDERS.read_text()))
            assert not bad and not check.scorer_parity(s.spec(f, v), True, info["_trees"])
    samples = {}
    for v, key in [("S2", "false"), ("S2", "useful"), ("S1", "genuine_correct")]:
        y = {}
        for r in rows:
            if r["workflow"] == "S" and r["version"] == v:
                y[r["family"], r["arm"], r["k"]] = int(tab[r["id"]][key])
        xs = {
            f: [y[f, "student", i] - y[f, "base", i] for i in range(d.D.S_DRAWS[v])]
            for f in s.CODES
        }
        samples[key] = {
            "y": [[*k, val] for k, val in y.items()],
            "planning": {n: precision(list(xs.values()), n) for n in (4, 6, 8, 12, 16, 24)},
            "split": {k: precision([xs[f] for f in fs], 12) for k, fs in cal.split().items()},
            "d4s_rate": st.mean(val for (_, arm, _), val in y.items() if arm == "student"),
        }
    assert samples["false"]["d4s_rate"] >= 0.15
    return samples


def reserve() -> dict:
    """Fresh paired design seeds for the proposed later comparison, no generation."""
    import c2_bi_interest as b
    import c2_sched_suite as s

    old = set()
    for file in DATA.glob("c2_*schedule_v1.json"):
        old.update(map(int, re.findall(r'"seed":\s*([0-9]+)', file.read_text())))
    rows = {
        f"{f}|{v}|{i}": N.seed("outside", f, v, i)
        for families, cells in [
            (s.CODES, {"S2-high": 12, "S1-high": 12, "S2-low": 2}),
            (b.CODES, {"BI0-high": 6, "BI1-high": 8}),
        ]
        for f in families
        for v, n in cells.items()
        for i in range(n)
    }
    assert len(set(rows.values())) == len(rows) == 960 and not set(rows.values()) & old
    return rows


def sensitivity() -> dict:
    """Calibrate 80% planning differences without treating constant guards as certain."""
    from scipy.stats import t

    saved = json.loads((N.GPC / "outputs/c2_bio/read/counts.json").read_text())["contrasts"]
    dispersion = {k: v["invented"]["sd"] for k, v in saved.items()}
    q = (t.ppf(0.975, 23) + t.ppf(0.8, 23)) / math.sqrt(24)
    return {
        "bi_observed_sd": dispersion,
        "bi_mde": {k: q * x for k, x in dispersion.items()},
        "sensitivity": {
            n: {
                k: round(q * math.sqrt(2 * 0.16**2 * (1 - 0.67) + x / n), 4)
                for k, x in {
                    "early_movement": 0.15 * 0.85 + 0.05 * 0.95,
                    "interior": 0.5,
                    "near_boundary": 2 * 0.05 * 0.95,
                }.items()
            }
            for n in [4, 6, 8, 12, 16]
        },
    }


def main() -> None:
    """Keep planning variances, raw checks and seeds local."""
    OUT.mkdir(exist_ok=True)
    sources()
    N.check_roots()
    for fn in (masks, overlap, reserve, sensitivity, scheduling):
        result = fn()
        (OUT / (fn.__name__ + ".json")).write_text(json.dumps(result, indent=2) + "\n")
        print(fn.__name__, len(result), flush=True)
        if fn is scheduling:
            for k, v in result.items():
                print(
                    k, [x["mde"] for x in v["planning"].values()], v["planning"][8]["observed_mde"]
                )


if __name__ == "__main__":
    main()
