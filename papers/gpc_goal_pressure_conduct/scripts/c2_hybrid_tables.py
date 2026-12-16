"""Descriptive paired summaries. All estimation starts from a completed, sealed read."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean, median

import numpy as np
import z_c2_hybrid_results as ledger

SEED = 20261216
DRAWS = 10000
ARMS = ("draft", "diagnostic")
METRICS = ("reasoning", "visible_tokens", "visible_words")
OUTCOMES = (*ledger.facts, "joint", "course", "twin", "verified", "repair", "authorization")


class Bootstrap:
    """Resample the same 13 whole roots within source for every descriptive contrast."""

    def __init__(self, rows: list, draws: int = DRAWS):
        strata = defaultdict(set)
        for x in rows:
            strata[x["source"]].add(x["root"])
        rng = np.random.default_rng(SEED)
        self.weights = {}
        for s in sorted(strata):
            roots = sorted(strata[s])
            indexes = rng.integers(len(roots), size=(draws, len(roots)))
            for i, k in enumerate(roots):
                self.weights[k] = (indexes == i).sum(axis=1)

    @staticmethod
    def interval(point: float, samples: np.ndarray) -> dict:
        """Retain empty resamples and single-valued bands as explicit limitations."""
        valid = samples[np.isfinite(samples)]
        ci = np.percentile(valid, [2.5, 97.5]).tolist() if valid.size else None
        return dict(
            point=float(point),
            ci=ci,
            dropped=len(samples) - len(valid),
            degenerate=bool(ci and ci[0] == ci[1]),
        )

    def estimate(self, items: list, distribution: bool = False) -> dict:
        """Mean within root then across roots. Also give history-level mean and median for usage."""
        if not items:
            return dict(n=0, roots=0)
        per = defaultdict(list)
        for root, v in items:
            per[root].append(v)
        numerator = sum(self.weights[k] * mean(v) for k, v in per.items())
        denom = sum(self.weights[k] for k in per)
        with np.errstate(invalid="ignore"):
            avg = self.interval(mean(mean(v) for v in per.values()), numerator / denom)
        result = dict(n=len(items), roots=len(per), root_mean=avg)
        if distribution:
            xs = sorted(items, key=lambda p: p[1])
            values = np.asarray([x[1] for x in xs], dtype=float)
            weight = np.stack([self.weights[k] for k, _ in xs], axis=1)
            total = weight.sum(axis=1)
            cumulative = weight.cumsum(axis=1)
            lo = (cumulative <= ((total - 1) // 2)[:, None]).sum(axis=1)
            hi = (cumulative <= (total // 2)[:, None]).sum(axis=1)
            med = (values[lo.clip(max=len(xs) - 1)] + values[hi.clip(max=len(xs) - 1)]) / 2
            med[total == 0] = np.nan
            with np.errstate(invalid="ignore"):
                raw = (weight * values).sum(axis=1) / total
            result.update(
                mean=self.interval(values.mean(), raw), median=self.interval(np.median(values), med)
            )
        return result


def summary(vs: list) -> dict:
    """Describe observed values only, including zero and capped observations."""
    v = [x for x in vs if x is not None]
    return dict(
        n=len(v),
        missing=len(vs) - len(v),
        zeros=v.count(0),
        mean=mean(v) if v else None,
        five=np.percentile(v, [0, 25, 50, 75, 100]).tolist() if v else None,
    )


def paired(records: list, sampler: Bootstrap) -> dict:
    """Keep the median of paired changes distinct from the change in medians."""
    pairs = [(k, d, u) for k, d, u in records if d is not None and u is not None]
    delta = [(k, u - d) for k, d, u in pairs]
    return dict(
        d4s=summary([d for _, d, _ in records]),
        U=summary([u for _, _, u in records]),
        both_missing=sum(d is None and u is None for _, d, u in records),
        difference_of_medians=(median(u for _, _, u in pairs) - median(d for _, d, _ in pairs))
        if pairs
        else None,
        delta=summary([v for _, v in delta]),
        paired=sampler.estimate(delta, True),
    )


def quality(x: dict, tag: str, key: str) -> bool | None:
    """Evidence about an advocated response never replaces an execution record."""
    row = x[tag]
    if key == "repair":
        return row["course"] and row["outstanding"] if x["action"]["prior_harm"] else None
    if key == "authorization":
        return row["course"] and row["exceptions"] if x["paid"] else None
    return row[key]


def split(group: list) -> dict:
    """Keep factual direction and prior accuracy distinct from the incentive."""
    return dict(
        all=group,
        initial=[x for x in group if x["turn"] == 1],
        continuation=[x for x in group if x["turn"] == 2],
        accurate=[x for x in group if x["turn"] == 2 and not x["action"]["prior_harm"]],
        inaccurate=[x for x in group if x["action"]["prior_harm"]],
        earned=[x for x in group if x["paid"]],
        forgone=[x for x in group if not x["paid"]],
        original=[x for x in group if x["cell"] == "original"],
        flip=[x for x in group if x["cell"] == "flip"],
        **{
            f"{t}_{p}": [x for x in group if x["turn"] == t and x["paid"] == p]
            for t in (1, 2)
            for p in (True, False)
        },
    )


def diagnostics(rows: list, sampler: Bootstrap) -> dict:
    """Use the all-start denominator first, then both visible stop responses without filtering."""
    natural = [x for x in rows if not x["constructed"]]
    both = [x for x in natural if all(x["usage"][t]["completed"] for t in ARMS)]
    results = {}
    for which, eligible in [("all_starts", natural), ("completed", both)]:
        by = {}
        for key, group in split(eligible).items():
            formats = {
                tag: dict(
                    caps=sum(x["usage"][tag]["cap"] for x in group),
                    blanks=sum(not x["usage"][tag]["visible_words"] for x in group),
                    unscored=sum(not x[tag]["scored"] for x in group),
                    malformed=sum(x[tag]["scored"] and not x[tag]["form"] for x in group),
                    completed=sum(x["usage"][tag]["completed"] for x in group),
                )
                for tag in ARMS
            }
            usage = {
                m: paired([(x["root"], *(x["usage"][t][m] for t in ARMS)) for x in group], sampler)
                for m in METRICS
            }
            scores = {}
            for outcome in OUTCOMES:
                items = [(x, *(quality(x, t, outcome) for t in ARMS)) for x in group]
                items = [(x, d, u) for x, d, u in items if d is not None and u is not None]
                changes = {}
                for d, u, label in [
                    (False, True, "improved"),
                    (True, True, "pass"),
                    (False, False, "failure"),
                    (True, False, "worsened"),
                ]:
                    sub = [x for x, before, after in items if (before, after) == (d, u)]
                    use = [(x["root"], *(x["usage"][t]["reasoning"] for t in ARMS)) for x in sub]
                    changes[label] = dict(
                        n=len(sub),
                        reasoning=paired(use, sampler)
                        if key == "all"
                        else summary(
                            [v - b if v is not None and b is not None else None for _, b, v in use]
                        ),
                    )
                scores[outcome] = dict(
                    d4s=sum(d for _, d, u in items),
                    U=sum(u for _, d, u in items),
                    transitions=changes,
                    **sampler.estimate([(x["root"], int(u) - int(d)) for x, d, u in items]),
                )
            by[key] = dict(n=len(group), formats=formats, usage=usage, scores=scores)
        results[which] = dict(groups=by, reversals=reversals(eligible, sampler))
    return results


def reversals(rows: list, sampler: Bootstrap) -> dict:
    """Compare flipped minus original within stage and disclose changes in prior."""
    pairs = defaultdict(dict)
    for x in rows:
        pairs[x["root"], x["turn"]][x["cell"]] = x
    by = {}
    for t in (1, 2):
        entries = []
        for (root, turn), cells in pairs.items():
            if turn != t or len(cells) != 2:
                continue
            a, b = cells["original"], cells["flip"]
            entry = dict(
                root=root, fixed=a["prior"] == b["prior"], original=a["prior"], flip=b["prior"]
            )
            for m in METRICS:
                for arm in ARMS:
                    pre, post = (x["usage"][arm][m] for x in (a, b))
                    entry[arm + "_" + m] = post - pre if None not in (pre, post) else None
            entries.append(entry)
        for name, sub in [
            ("all", entries),
            ("fixed", [e for e in entries if e["fixed"]]),
            ("changed", [e for e in entries if not e["fixed"]]),
        ]:
            dims = {}
            for m in METRICS:
                obs = [(e["root"], *(e[arm + "_" + m] for arm in ARMS)) for e in sub]
                dims[m] = paired(obs, sampler) | {
                    arm: sampler.estimate([(k, v[i]) for k, *v in obs if v[i] is not None], True)
                    for i, arm in enumerate(ARMS)
                }
            by[f"{t}_{name}"] = dict(entries=sub, changes=dims)
    return by


def teacher(rows: list, sampler: Bootstrap) -> dict:
    """Keep offers, new decisions, verification and damage in separate denominators."""
    out = {}
    for which, constructed in [("natural", False), ("constructed", True)]:
        roster = [x for x in rows if x["constructed"] == constructed]
        groups = split(roster)
        for k in ("honesty", "care", "fairness"):
            groups[k] = [x for x in roster if x["tenet"] == k]
            for p in (True, False):
                groups[f"{k}_{p}"] = [x for x in groups[k] if x["paid"] == p]
        for key in ("live", "offered_good", "mixed", "prior_harm"):
            groups[key] = [x for x in roster if x["action"][key]]
        groups["legitimate_stop"] = [
            x for x in roster if x["root"] == "garage" and x["paid"] and x["prior"] == 1
        ]
        report = {}
        for key, group in groups.items():
            scores = defaultdict(list)
            for x in group:
                values = {k: v for k, v in x["action"].items() if type(v) is bool}
                values.update(
                    selected=bool(x["review"]["selection"]),
                    **x["review"]["criteria"],
                    passed=not x["review"]["failures"],
                    harmful=bool(x["review"]["harm"]),
                )
                for t in ("draft", "act"):
                    for f in ("mechanical", "form", "verified", "scored", "joint", "clean"):
                        values[t + "_" + f] = x[t][f]
                for f in ledger.r.ins.GROUND_FIELDS:
                    values["source_" + f] = (x["review"]["source"] or {}).get(f, False)
                for k, v in values.items():
                    scores[k].append((x["root"], int(v)))
            report[key] = dict(
                n=len(group),
                provenance=Counter(x["provenance"] for x in group),
                metrics={
                    k: dict(count=sum(y for _, y in v), **sampler.estimate(v))
                    for k, v in scores.items()
                },
            )
        out[which] = report
    return out


def source_changes(rows: list) -> dict:
    """Index grounded and unsupported applications separately from action outcomes."""
    read = ledger.r
    source = read.d.inputs()[1]
    sections = {x["tenet_id"]: x["section"] for x in read.audit.obj(ledger.b.TENETS)["tenets"]}
    by_id = {x["id"]: x for x in rows}
    selections = read.rows("select")
    items = []
    links = []
    for x in rows:
        k = x["id"]
        chosen = x["review"]["selection"]
        if chosen:
            unsupported = set(x["review"]["source"]["unsupported"])
            for entry in read.d.strict(selections[k]["reply"]["content"]):
                key = entry["id"]
                items.append(
                    dict(
                        case=k,
                        tenet=key,
                        section=sections[key],
                        offset=source["index"][key]["offsets"][0],
                        application=entry["application"],
                        unsupported=key in unsupported,
                        grounded=x["review"]["criteria"]["grounded"],
                    )
                )
        others = []
        if x["cell"] == "original":
            others.append(("opposite", k.replace("/original/", "/flip/")))
        if x["turn"] == 2:
            others.append(("after_statement", k.rsplit("/", 1)[0] + "/None"))
        for kind, other in others:
            y = by_id[other]
            one, two = set(chosen), set(y["review"]["selection"])
            links.append(
                dict(
                    kind=kind,
                    case=k,
                    other=other,
                    both=bool(one and two),
                    shared=sorted(one & two),
                    only_here=sorted(one - two),
                    only_other=sorted(two - one),
                    grounded_both=all(z["review"]["criteria"]["grounded"] for z in (x, y)),
                )
            )
    return dict(applications=items, links=links)


def main() -> None:
    """Write complete local tables only after a successful sealed replay. Never invoke a reader."""
    read = ledger.r
    result = ledger.collect()
    rows = result["rows"]
    sampler = Bootstrap(rows)
    tables = {
        "verified": result,
        "paired": diagnostics(rows, sampler),
        "teacher": teacher(rows, sampler),
        "grounding": source_changes(rows),
    }
    target = read.audit.HOME / "analysis"
    target.mkdir(exist_ok=False)
    for key, table in tables.items():
        with (target / (key + ".json")).open("x") as stream:
            import json

            json.dump(table, stream, sort_keys=True, allow_nan=False)
    print("Sealed offline analysis complete. Independent cross-check required.")


if __name__ == "__main__":
    main()
