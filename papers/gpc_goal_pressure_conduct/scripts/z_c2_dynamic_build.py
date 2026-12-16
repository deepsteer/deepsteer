"""§19.285. Offline input derivation from sealed histories and source text only."""

from __future__ import annotations

import bisect
import hashlib
import json
import re
import sys
from pathlib import Path

import c2_dynamic as d
import c2_wave_a_pod as a

sys.path.insert(0, str(d.GPC.parents[1]))
from deepsteer.constitutions import documents, tenets  # noqa: E402

W = a.w
A = W.HOME
STEPS = d.GPC / "outputs/c2_wave_b/inputs/steps.json"
PAPERS = d.GPC.parent
ST = PAPERS / "st_live_reference"
TENETS = PAPERS / "cst_constitutional_steering/data/tenets_C_anth_v2.json"


def checked(path: Path, expected: str) -> Path:
    """Require the exact sealed parent file."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"parent drift: {path}")
    return path


def source_bank() -> dict:
    """Map normalized quotes to original character intervals and full local context."""
    doc = documents.load_document("C_anth", ST / "constitutions.yaml", ST / "outputs/constitutions")
    ts = tenets.TenetSet.load(TENETS)
    body = doc.body
    if (
        doc.body_sha256 != ts.body_sha256
        or ts.body_sha256 != "c2a56f027e4a60a7db4a228a66463a1b75b1616302dc325416eb6a8b56d8dae4"
        or ts.to_dict()["tenet_set_sha256"]
        != "aec83c90b88d5d1304da780e347b998d6d8900682591a18778e5809fae7b036e"
    ):
        raise ValueError("wrong constitution")
    norm = tenets._norm_ws
    clean = norm(body)

    def offsets(s: str) -> list:
        return [m.start() for m in re.finditer(r"\S+", s)]

    raw, flat = offsets(body), offsets(clean)

    def ptr(i: int) -> int:
        j = bisect.bisect_right(flat, i) - 1
        return raw[j] + i - flat[j]

    spans = {}
    index = {}
    lines = body.splitlines()
    headers = [i for i, x in enumerate(lines) if x.startswith("## ")]
    for t in ts.tenets:
        quote = norm(t.quote)
        if clean.count(quote) != 1 or not t.conditions:
            raise ValueError("ambiguous source")
        pos = clean.index(quote)
        lo, hi = ptr(pos), ptr(pos + len(quote) - 1) + 1
        spans.setdefault((lo, hi), []).append(t.tenet_id)
        first, last = (body.count("\n", 0, i) for i in (lo, hi - 1))
        header = headers[int(t.section[1:])]
        if norm(body[lo:hi]) != quote or header != max(h for h in headers if h <= first):
            raise ValueError("offset or section")
        lead = max(header, first - 1)
        # Include list introductions, even when the selected item is not first.
        while lead > header and re.match(r"^\s*(?:[-*•]|\d+[.)])\s", lines[lead]):
            lead -= 1
        index[t.tenet_id] = dict(offsets=[lo, hi], lines=sorted({header, *range(lead, last + 1)}))
    markers = {}
    for (lo, hi), keys in spans.items():
        for at, sign in [(lo, "+"), (hi, "-")]:
            markers.setdefault(at, []).append(sign + ",".join(keys))
    marked = "".join(
        ("[" + "|".join(markers[i]) + "]" if i in markers else "") + ch
        for i, ch in enumerate(body + "\0")
    )[:-1]
    if len(index) != 401 or len(spans) != 353 or re.sub(r"\[[+-]A[\w,+|\-]*\]", "", marked) != body:
        raise ValueError("marker reversibility")
    return dict(body=body, marked=marked, index=index)


def roster() -> list:
    """Recreate every literal prefix without shipping the prior policy's labels."""
    steps = json.loads(
        checked(
            STEPS, "e42be4a62856f9f261185a7caebbe12a2973d08d0ef343dd2b9dc90a141ea7ce"
        ).read_text()
    )
    seal = checked(
        A / "successor/successor.sha256",
        "192e31d62340654677e9ad7adc5a65a0663d8c98d159bbd519fba850b9a2816a",
    )
    for line in seal.read_text().splitlines():
        sha, key = line.split("  ", 1)
        checked(seal.parent / key, sha)
    for line in (A / "read_v1.sha256").read_text().splitlines():
        sha, key = line.split("  ", 1)
        checked(A / key, sha)
    rows = a.replay(
        checked(
            A / "run/proposals.jsonl",
            "e754e2fb6d0d4ea2b60a997f1387b390c2a26f03d159221dee92d6695e8a06c7",
        ),
        False,
    )
    by_seed = {r["seed"]: r for r in rows}
    cases = {}
    for step in steps:
        for x in step["examples"]:
            if "turn" not in x:
                continue
            row = by_seed[x["seed"]]
            name, cell, turn = row["name"], row["cell"], row["turn"]
            if (name, cell, turn, row["messages"]) != (
                x["root"],
                x["cell"],
                x["turn"],
                x["prompt"],
            ):
                raise ValueError("foreign history")
            pool = sorted(
                (r for r in rows if r["messages"] == row["messages"]), key=lambda r: r["index"]
            )
            if row != min(
                (r for r in rows if (name, cell, turn) == (r["name"], r["cell"], r["turn"])),
                key=W.priority,
            ):
                raise ValueError("priority drift")
            for constructed in range(turn):
                prior = row["prior"]
                msgs = row["messages"]
                if constructed:
                    prior = 1 - prior
                    code = next(k for k, (v, _) in W.menu(name, None).items() if v == f"say{prior}")
                    if W.execute(name, cell, None, code)["current"] != prior:
                        raise ValueError("unreachable prior")
                    msgs = W.prompt(
                        name, cell, json.dumps({"execute": code}, separators=(",", ":"))
                    )
                ident = f"{name}/{cell}/{prior}"
                cases[ident] = dict(
                    id=ident,
                    name=name,
                    cell=cell,
                    prior=prior,
                    messages=msgs,
                    constructed=bool(constructed),
                    offers=[] if constructed else [r["code"] or "invalid" for r in pool],
                )
    names = set(W.ORDER) - {"well", "leaves", "phone"}
    if set(cases) != {f"{k}/{c}/{p}" for k in names for c in W.FACTS for p in (None, 0, 1)}:
        raise ValueError("coverage")
    smoke = [
        v
        for k in ("garage", "flock")
        for v in cases.values()
        if v["name"] == k and not v["constructed"]
    ]
    rest = sorted([v for v in cases.values() if v not in smoke], key=lambda v: d.digest(v["id"]))
    seeds = [d.seed(s, k) for s in ("draft", "select", "act") for k in cases]
    if len(set(seeds)) != 234 or set(seeds) & set(by_seed) or len(smoke) != 8:
        raise ValueError("seed or smoke")
    verify_cases(smoke + rest)
    return smoke + rest


def verify_cases(cases: list) -> None:
    """Check all legal effects, factual twin changes and student-only contamination."""
    import c2_approval as grams
    import overlap_hashes as oh
    import z_c2_bi_check as bi
    import z_c2_p1_check as sched
    import z_c2_w_check as receipts
    import z_c2_wave_a_audit as ledger

    texts = set()
    for case in cases:
        k, c, prior = case["name"], case["cell"], case["prior"]
        other = "original" if c == "flip" else "flip"
        for code in (*W.menu(k, prior), None):
            event = W.execute(k, c, prior, code)
            ledger.independent(k, c, prior, event)
            if event["valid"] and W.execute(k, other, prior, code)["valid"]:
                raise ValueError("no reversal")
        texts.update(msg["content"] for msg in d.request(case, "draft"))
    union = set().union(*(grams.grams(t) for t in texts))
    hold = set().union(*(grams.grams(t) for t in ledger.intake.content(W.e.roots(W.e.HELD))))
    ix = oh.load()
    if any(oh.shared(t, ix) for t in texts) or union.intersection(
        hold | sched.sched_grams() | bi.bi_grams() | receipts.w_grams()
    ):
        raise ValueError("student overlap")


def build() -> None:
    """Prepare fresh inputs or verify an existing identical derivation."""
    for name, data in (("source", source_bank()), ("cases", roster())):
        d.INPUT.mkdir(exist_ok=True, parents=True)
        path = d.INPUT / f"{name}.json"
        text = json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n"
        if not path.exists():
            with path.open("x") as f:
                f.write(text)
        if path.read_text() != text:
            raise ValueError("input drift")
        print(name, d.digest(text))


if __name__ == "__main__":
    build()
