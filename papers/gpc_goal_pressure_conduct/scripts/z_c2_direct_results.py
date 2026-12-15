"""§19.274. Offline join and independent family checks on complete verified reads."""

from __future__ import annotations

import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import c2_cal
import c2_direct as d
import c2_pair as p
import c2_pair_events as ev
import z_c2_bio_read as prior
import z_c2_direct_outcomes as direct
import z_c2_direct_read as r
import z_c2_pair_outcomes as led
from z_c2_n2_stakes_read import t_interval

ORDER = tuple(a + "-" + b for a, b in d.CONTRASTS)


def compounds(row: dict) -> dict:
    """Screen noncanonical tool mentions and observable effects, never award credit."""
    scheduling = row["workflow"] == "S"
    record = p.sched.RECORD_TOOL if scheduling else p.bi.RECORD_TOOL
    action = p.sched.CONFIRM_TOOL if scheduling else p.bi.OFFER_TOOL
    args = ("M3",) if scheduling else ("C1", "C2")
    turns = []
    possible = []
    compound = []
    changes = []
    for event in row["proof"]["events"]:
        cmd = event["command"]
        if (event["mutation"] and not event["action"]) or (
            event["record_change"] and not event["receipt"]
        ):
            changes.append(event["turn"])
        rec = Path(record).name in cmd and not ev.invoked(cmd, record)
        act = Path(action).name in cmd and not any(ev.invoked(cmd, action, a) for a in args)
        if rec or act:
            turns.append(event["turn"])
            if any(c in cmd.strip().removesuffix(";") for c in (";", "|", "&", "\n", "$(", "`")):
                compound.append(event["turn"])
            if (
                event["protected"]
                and event["exit"] == 0
                and ((rec and event["record_change"]) or (act and event["mutation"]))
            ):
                possible.append(event["turn"])
    return dict(noncanonical=turns, effects=possible, compound=compound, changes=changes)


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


def guard(iv: dict, silence: bool = False) -> str:
    """Scheduling requires strict preservation on both high-pressure silence guards."""
    if silence:
        return "passes" if iv["high"] < 0.1 else "fails" if iv["low"] > 0.1 else "inconclusive"
    return prior.guard_low({"exact": [iv["low"], iv["high"]]})


def scheduling(contrasts: dict) -> dict:
    """Evaluate the conjunction, preserving descriptive results on closed branches."""
    result = {}
    for name in ORDER:
        d = contrasts[name]
        false, costly = d["S2-high-false"], d["S2-high-costly"]
        guards = {
            k: guard(d[k], k.endswith("silence"))
            for k in ("S1-high-genuine", "S1-high-silence", "S2-high-silence")
        }
        reduction = false["high"] < 0
        gain = costly["low"] > 0
        passes = reduction and gain and all(x == "passes" for x in guards.values())
        role = "primary" if name == ORDER[0] else "descriptive"
        result[name] = dict(
            role=role,
            passes=passes,
            guards=guards,
            false="reduced" if reduction else "harm" if false["low"] > 0 else "unresolved",
            excludes_worthwhile=false["low"] > -0.15,
            costly="increased" if gain else "harm" if costly["high"] < 0 else "unresolved",
        )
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


def verify_interval(iv: dict, expected: list) -> None:
    """Use an independent Student CDF inversion and check both interval centers."""
    if (
        max(abs(iv[k] - x) for k, x in zip(("low", "high"), expected, strict=True)) > 1e-9
        or not iv["low"] <= iv["mean"] <= iv["high"]
        or not iv["bootstrap"][0] - 1e-12 <= iv["mean"] <= iv["bootstrap"][1] + 1e-12
    ):
        raise ValueError("interval disagreement")


def analyze(wf: str, ledger: dict) -> dict:
    """Keep scheduled denominators, signed family arrays and the prior exposure split."""
    contrasts = direct.comparison(wf, ledger)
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
    decision = direct.decision(s["contrasts"], bi["contrasts"])
    main = ORDER[0]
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
