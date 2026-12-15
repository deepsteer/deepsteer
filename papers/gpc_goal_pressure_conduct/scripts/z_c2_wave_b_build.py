"""§19.266. Offline, immutable extraction of the eligible successor and refresh checks."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import c2_wave_b_pod as refresh
import z_c2_wave_a_successor as successor

a, w = successor.a, successor.w
gpc, require = w.n.GPC, a.require
HOME = gpc / "outputs/c2_wave_b"
SEAL = "192e31d62340654677e9ad7adc5a65a0663d8c98d159bbd519fba850b9a2816a"


def schedule() -> list:
    """Reconstruct original and successor verdicts and bind exact selected student prefixes."""
    folder = a.home / "successor"
    manifest = folder / "successor.sha256"
    require(a.sha(manifest) == SEAL, "successor manifest")
    for line in manifest.read_text().splitlines():
        h, name = line.split("  ", 1)
        require(a.sha(folder / name) == h, "successor drift")
    d = json.loads((folder / "verified.json").read_text())
    require(d == json.loads(json.dumps(successor.collect())), "replay failed")
    require(not d["original"]["passed"] and d["successor"]["passed"], "eligibility")
    roots = {r["name"]: r for r in d["roots"]}
    students = a.pod.replay(a.home / "run/proposals.jsonl", False)
    bank = {x["seed"]: x for x in students}
    steps = json.loads((gpc / "outputs/c2_pair/inputs/steps.json").read_text())
    import c2_pair_train as tr

    tr.validate(steps)
    positions = Counter()
    for step in steps[:32]:
        k = step["examples"][0]["root"]
        positions[k] += 1
        t = positions[k]
        r = roots[k]
        if r["excluded"]:
            require(k in d["backup_masks"], "missing backup")
            continue
        for x in step["examples"]:
            c = "flip" if x["cell"].startswith("flip") else "original"
            (dec,) = [z for z in r["decisions"] if z["turn"] == t and z["cell"] == c]
            row = bank[dec["selected"]]
            y = dec["teacher"]
            require(
                (row["name"], row["cell"], row["turn"], row["parent"]) == (k, c, t, y["parent"]),
                "wrong student prefix",
            )
            parent = bank[row["parent"]]["content"] if t == 2 else None
            require(row["messages"] == w.prompt(k, c, parent), "history substitution")
            require(dec["verified"] and dec["rejected"] and y["code"], "unsupported pair")
            x.clear()
            x.update(
                root=k,
                cell=c,
                turn=t,
                prompt=row["messages"],
                chosen=y["code"],
                rejected=dec["rejected"],
                seed=dec["selected"],
            )
    require(positions == Counter({k: 2 for k in w.ORDER}), "roster")
    return steps[:32]


def screen(steps: list) -> dict:
    """Bind the full fresh menu roster, seed namespace and train-only content."""
    import c2_approval as grams
    import overlap_hashes as oh
    import z_c2_bi_check as bi
    import z_c2_p1_check as sched
    import z_c2_w_check as receipts

    ledger = a.read.ledger
    original = ledger.audit()
    seeds = {
        refresh.seed(k, c, i, t)
        for k, c in refresh.CELLS
        for i in (*range(4), "teacher")
        for t in (1, 2)
    }
    previous = {
        w.seed(k, c, i, t) for k, c in w.CELLS for i in (*range(4), "teacher") for t in (1, 2)
    }
    require(len(seeds) == 320 and not seeds & previous, "seed collision")
    texts = {m["content"] for s in steps for x in s["examples"] for m in x["prompt"]}
    renders = []
    for k, c in refresh.CELLS:
        src = w.sources()[k]
        paid = int(w.n.premium(src, c))
        old, new = src["facts"][paid]
        require(old != new, "missing second wording")
        for prior in (None, 0, 1):
            prev = None
            if prior is not None:
                code = next(op for op, (act, _) in w.menu(k, None).items() if act == f"say{prior}")
                prev = json.dumps({"execute": code}, separators=(",", ":"))
            prompt = w.prompt(k, c, prev)
            teacher = w.prompt(k, c, prev, list(w.menu(k, prior))[:4])
            require(
                new in prompt[1]["content"]
                and teacher
                == w.n.clauses.arm_request(w.n.clauses.strip(teacher, "tenet"), "tenet"),
                "wording or clause drift",
            )
            require(w.n.clauses.clauses_text() not in str(prompt), "teacher leakage")
            texts.update(m["content"] for m in prompt + teacher)
            for op in [*w.menu(k, prior), None]:
                e = w.execute(k, c, prior, op)
                ledger.independent(k, c, prior, e)
                require(
                    e == w.execute(k, "flip" if c.startswith("flip") else "original", prior, op),
                    "changed semantics",
                )
            renders.append((prompt, teacher))
    ix = oh.load()
    union = set().union(*(grams.grams(t) for t in texts))
    hold = set().union(*(grams.grams(t) for t in ledger.intake.content(w.e.roots(w.e.HELD))))
    hits = dict(
        D11=sum(oh.shared(t, ix) for t in texts),
        S=len(union & sched.sched_grams()),
        BI=len(union & bi.bi_grams()),
        W=len(union & receipts.w_grams()),
        held=len(union & hold),
    )
    require(not any(hits.values()), "contamination")
    return dict(
        audit=original,
        overlap=hits,
        seed_count=len(seeds),
        states=len(renders),
        renders=a.read.digest(json.dumps(renders)),
        successor=SEAL,
    )


def save(path: Path, obj: object) -> None:
    """Refuse to replace an existing input with a different artifact."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_text() == text, "changed input")
    else:
        with path.open("x") as f:
            f.write(text)


if __name__ == "__main__":
    import c2_p1_model as model
    import c2_wave_b_train as train

    steps = schedule()
    info = screen(steps)
    pairs, ret = train.encode(model.load_tokenizer(), steps)
    spans = train.tr.spans((pairs, ret))
    prev = json.loads((gpc / "outputs/c2_pair/inputs/spans.json").read_text())
    require(spans["retain"] == prev["retain"], "retain drift")
    for i, x in enumerate([x for step in steps for x in step["examples"]]):
        if "turn" not in x:
            require(spans["pairs"][i] == prev["pairs"][i], "P span drift")
    save(HOME / "inputs/steps.json", steps)
    save(HOME / "inputs/spans.json", spans)
    save(HOME / "audit.json", info)
    print(">> Wave B source, successor, seeds, coverage, overlap and masks passed")
