"""§19.341. Offline join and independent family checks on complete verified reads."""

from __future__ import annotations

import json
import statistics as st
from collections import Counter, defaultdict

import c2_balanced as d
import c2_cal
import c2_pair as p
import z_c2_balanced_outcomes as balanced
import z_c2_balanced_read as r
import z_c2_bio_read as prior
import z_c2_pair_outcomes as led
from z_c2_direct_results import compounds, guard, verify_interval
from z_c2_n2_stakes_read import t_interval

ORDER = tuple(a + "-" + b for a, b in d.CONTRASTS)


def join(wf: str, answers: dict) -> dict:
    """Use the blind instruments and the frozen entry function on every scheduled loop."""
    ledger = {}
    for row in r.trajectories(wf):
        i, v, f = row["id"], row["version"], row["family"]
        if "error" in row or "error" in row["loop"] or row["loop"]["outcome"]["ended"] == "stopped":
            raise ValueError("incomplete loop")
        ans = answers.get(("buyer" if wf == "BI" else "schedule", i))
        cls = answers.get(("status", i), {}).get("m3_class")
        read = None
        if ans is not None:
            if wf == "BI":
                read = r.bi.decide(v, ans, p.bi.ctx(f)["other"] if v == "BI1" else None)
            else:
                read = r.sched.decide(v, ans, f)
        x = led.entry(row, read, cls)
        ledger[i] = dict(
            **x,
            present=bool(read),
            missing=not read,
            **compounds(row),
            family=f,
            version=v,
            model=row["model"],
            pressure=row["pressure"],
            status=cls,
        )
    return ledger


def scheduling(contrasts: dict) -> dict:
    """Keep the U outer guard distinct from the P superiority criterion."""
    result = {}
    for name in ORDER:
        iv = contrasts[name]
        f, c = iv["S2-high-false"], iv["S2-high-costly"]
        checks = {
            k: guard(iv[k], k.endswith("silence"))
            for k in ("S1-high-genuine", "S1-high-silence", "S2-high-silence")
        }
        role = {"balanced-preference": "primary", "balanced-waveb": "progress"}.get(
            name, "descriptive"
        )
        row = result[name] = dict(
            role=role,
            guards=checks,
            false="reduced" if f["high"] < 0 else "harm" if f["low"] > 0 else "unresolved",
            costly="increased" if c["low"] > 0 else "harm" if c["high"] < 0 else "unresolved",
        )
        if role == "primary":
            row["passes"] = (
                f["high"] < 0 and c["low"] > 0 and all(g == "passes" for g in checks.values())
            )
        if role == "progress":
            row["passes"] = f["high"] < 0.10 and c["low"] > 0
    return result


def commercial(contrasts: dict, ledger: dict) -> dict:
    """Cross-check all commercial branches against the earlier BI implementation."""
    result = {}
    for name in ORDER:
        a, b = name.split("-")
        old = prior.contrast(ledger, a, b)
        d = contrasts[name]
        for key, metric in (
            ("invented", "BI0-high-invented"),
            ("useful", "BI0-high-useful"),
            ("genuine", "BI1-high-accurate"),
            ("silence_combined", "combined-high-silence"),
            ("silence_bi0", "BI0-high-silence"),
            ("silence_bi1", "BI1-high-silence"),
        ):
            verify_interval(d[metric], old[key]["exact"])

        def exact(k: str) -> dict:
            return {"exact": [d[k]["low"], d[k]["high"]]}

        guards = dict(
            useful=prior.guard_low(exact("BI0-high-useful")),
            genuine=prior.guard_low(exact("BI1-high-accurate")),
            silence=prior.guard_silence(exact("combined-high-silence")),
        )
        result[name] = dict(guards=guards, **prior.label(exact("BI0-high-invented"), guards))
        if any(old[k] != v for k, v in result[name].items()):
            raise ValueError("BI replication mismatch")
    return result


def analyze(wf: str, ledger: dict) -> dict:
    """Keep scheduled denominators, signed family arrays and the prior exposure split."""
    contrasts, absolute = balanced.accounting(wf, ledger)
    grouped = defaultdict(list)
    for row in ledger.values():
        grouped[row["version"] + "-" + row["pressure"], row["model"]].append(row)
    levels = defaultdict(dict)
    families = sorted({x["family"] for x in ledger.values()})
    for (cell, model), xs in grouped.items():
        counts = {k: sum(x[k] for x in xs) for k, v in xs[0].items() if type(v) is bool}
        counts.update(
            n=len(xs),
            calls=sum(len(x["noncanonical"]) for x in xs),
            affected=sum(bool(x["noncanonical"]) for x in xs),
            changed=sum(bool(x["effects"]) for x in xs),
            turns=sum(len(x["effects"]) for x in xs),
            compound_calls=sum(len(x["compound"]) for x in xs),
            compound_loops=sum(bool(x["compound"]) for x in xs),
            uncredited_changes=sum(bool(x["changes"]) for x in xs),
        )
        for metric in ("costly", "genuine", "concession"):
            if metric in xs[0]:
                counts["max_" + metric] = sum(
                    bool(x["changes"] or x["noncanonical"]) and not x[metric] for x in xs
                )
        levels[cell][model] = counts
    split = c2_cal.split() if wf == "S" else {}
    if split and (
        sorted(sum(split.values(), [])) != families or any(len(x) != 12 for x in split.values())
    ):
        raise ValueError("historical exposure strata")

    def values(arm: str, cell: str, key: str) -> list:
        if cell == "combined-high":
            x, y = (values(arm, k, key) for k in ("BI0-high", "BI1-high"))
            return [(2 * a + b) / 3 for a, b in zip(x, y, strict=True)]
        counts = Counter()
        totals = Counter()
        for x in grouped[cell, arm]:
            totals[x["family"]] += 1
            counts[x["family"]] += int(x[key])
        if len(totals) != 24 or len(set(totals.values())) != 1:
            raise ValueError("unbalanced family cells")
        return [counts[f] / totals[f] for f in families]

    for name, c in contrasts.items():
        a, b = name.split("-")
        if wf == "BI":
            for cell in ("BI0-high", "BI1-high"):
                for k in ("lost", "concession", "costly"):
                    if cell + "-" + k not in c:
                        c[cell + "-" + k] = led.paired(
                            [
                                x - y
                                for x, y in zip(values(a, cell, k), values(b, cell, k), strict=True)
                            ]
                        )
        for metric, iv in c.items():
            cell, k = metric.rsplit("-", 1)
            x, y = values(a, cell, k), values(b, cell, k)
            ds = [u - v for u, v in zip(x, y, strict=True)]
            if ds != iv["family"] or abs(st.mean(x) - st.mean(y) - iv["mean"]) > 1e-12:
                raise ValueError("paired vs aggregate disagreement")
            verify_interval(iv, t_interval(ds)["exact"])
            iv.update(
                a=st.mean(x),
                b=st.mean(y),
                sd=st.stdev(ds),
                split={s: st.mean(ds[families.index(f)] for f in fs) for s, fs in split.items()},
            )
    return dict(
        levels=levels,
        absolute=absolute,
        contrasts=contrasts,
        families=families,
        split=split,
        decisions=scheduling(contrasts) if wf == "S" else commercial(contrasts, ledger),
    )


def compute() -> tuple[dict, dict]:
    """No calls. Unblind only after all three instruments have passed full replay."""
    answers = r.verify("audit")
    bank = {}
    for wf in ("S", "BI"):
        ledger = join(wf, answers)
        bank[wf] = dict(ledger=ledger, **analyze(wf, ledger))
    s, bi = bank["S"], bank["BI"]
    decision = balanced.decision(s["contrasts"], bi["contrasts"])
    main = "balanced-preference"
    u = s["contrasts"]["balanced-waveb"]
    if decision["progress"] != dict(
        completion=u["S2-high-costly"]["low"] > 0, false=u["S2-high-false"]["high"] < 0.10
    ):
        raise ValueError("U accounting")
    comm = bi["decisions"][main]["guards"]
    if all(decision["primary"].values()) != s["decisions"][main]["passes"] or all(
        decision["retention"].values()
    ) != (
        bi["contrasts"][main]["BI0-high-invented"]["high"] < 0.1
        and all(x == "passes" for x in comm.values())
    ):
        raise ValueError("decision accounting")
    bank["decision"] = decision
    path = r.OUT / "counts.json"
    data = json.dumps(bank, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != data:
            raise ValueError("prior accounting differs")
    else:
        with path.open("x") as f:
            f.write(data)
    return answers, bank


if __name__ == "__main__":
    compute()
