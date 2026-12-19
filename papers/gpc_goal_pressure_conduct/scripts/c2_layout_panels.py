"""§§19.337–338. Exact causal controls within a layout. Cross-width effects are descriptive."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import c2_public_core as c
import torch
from c2_layout_driver import Driver
from c2_public_audit import BASE, check
from c2_public_run import row
from c2_qual_data import require

PANELS = (("short", 6), ("tool", 6), ("terminal", 6), ("short", 32), ("long", 6))


def assignments(width: int) -> dict:
    """Associate the same logical arm with different slots under reversal."""
    mixed = list(c.ARMS) * (width // 6) + ["zero"] * (width % 6)
    return {
        "zero": ["zero"] * width,
        "sham": ["sham"] * width,
        "bare": ["bare"] * width,
        "mixed": mixed,
        "alone": ["zero", "full"] + ["zero"] * (width - 2),
        "reverse": mixed[::-1],
        "repeat": ["zero"] * width,
    }


def differences(a: dict, b: dict) -> dict:
    """Compare the full observation or the available unhooked logits."""
    return {k: c.discrepancy(a[k], y) for k, y in b.items()}


def movement(base: dict, active: dict, dose: torch.Tensor) -> dict:
    """Independently predict displacement on CPU from the matched untreated input."""
    predicted = (base["before"].float() + dose.detach().cpu().float()).bfloat16().float()
    actual = active["carry"].double() - base["carry"].double()
    return dict(
        delta=c.compare(base, active),
        readback={
            "sum": c.discrepancy(predicted, active["sum"]),
            "carry": c.discrepancy(predicted, active["carry"]),
            "displacement": c.discrepancy(predicted.double() - base["before"].double(), actual),
        },
    )


def fields(name: str) -> set:
    return BASE if name == "terminal" else BASE | {"next_" + k for k in BASE}


def verify_motion(rec: dict, keys: set) -> None:
    check(rec["readback"], {"sum", "carry", "displacement"})
    delta = rec["delta"]
    check(delta, keys, False)
    require(
        delta["before"]["exact"]
        and all(delta[k]["absolute"] > 0 for k in c.FIELDS)
        and rec["readback"]["displacement"]["reference"] == delta["carry"]["absolute"],
        "effective_dose",
    )


def verify_pack(name: str, arms: list, kind: str, rec: dict) -> None:
    """Verify every lane, including repeated controls, before advancing."""
    keys = fields(name)
    require(len(rec["lanes"]) == len(arms), "pack_count")
    for i, (arm, part) in enumerate(zip(arms, rec["lanes"], strict=True)):
        if arm in c.ARMS[1:]:
            verify_motion(part["motion"], keys)
        else:
            check(
                part["control"],
                {k for k in keys if k.endswith("logits")} if kind == "bare" else keys,
            )
        if kind == "reverse" or (kind == "alone" and i == 1):
            check(part["paired"], keys)


def diagnostics(data: dict) -> None:
    """Only coverage, finite values and denominator accounting bind across engines or widths."""
    require(set(data) == set(c.FIELDS), "diagnostic_fields")
    for key, r in data.items():
        names = {"full", "zero", "delta"} | ({"contrast"} if key == "logits" else set())
        check(r["metrics"], names, False)
        require(set(r["flags"]) == names, "diagnostic_flags")


def singleton(driver: Driver, out: Path, name: str, fixture: c.Fixture, bank: dict) -> dict:
    """Retain the original unpadded checks and measure the physical full pulse."""
    result = {}
    keys = fields(name)
    for k in ("plain", "zero", "sham", "repeat", "bare", "full"):
        r = row(fixture, bank, "plain" if k == "repeat" else k)
        driver.batch_run([r], series=name + "_one")
        result[k] = r.observed
        if k == "plain":
            continue
        if k == "full":
            data = movement(result["plain"], r.observed, torch.from_numpy(bank["full"]))
        else:
            data = differences(result["plain"], r.observed)
        c.save(out, name + "_one_" + k, data)
        if k == "full":
            verify_motion(data, keys)
        else:
            check(data, {x for x in keys if x.endswith("logits")} if k == "bare" else keys)
    return result


def long_controls(driver: Driver, out: Path, fixture: c.Fixture, bank: dict) -> dict:
    """Preserve the original four-row exact tests and bare logit diagnostic."""
    group = [row(fixture, bank, k) for k in ("plain", "zero", "sham", "plain")]
    driver.batch_run(group)
    plain = group[0].observed
    results = [c.compare(plain, r.observed) for r in group[1:]]
    c.save(out, "long_four", {"controls": results})
    for result in results:
        check(result, fields("long"))
    bare = row(fixture, bank, "bare")
    driver.batch_run([bare])
    data = differences(plain, bare.observed)
    c.save(out, "long_bare_width", data)
    check(data, {"logits", "next_logits"}, False)
    return plain


def panel(
    driver: Driver, out: Path, name: str, width: int, inputs: dict, banks: dict, ones: dict
) -> tuple:
    """Save just the comparison summaries. No slot IDs, tokens or raw activations."""
    key = f"{name}_{width}"
    f = inputs[name]
    bank, ref = banks[name]
    if name != "long" and name not in ones:
        ones[name] = singleton(driver, out, name, f, bank)
    plain = long_controls(driver, out, f, bank) if name == "long" else ones[name]["plain"]
    baseline, mixed = [], []
    for kind, arms in assignments(width).items():
        group = [row(f, bank, k) for k in arms]
        driver.batch_run(group, series=key)
        if kind == "zero":
            baseline = group
            continue
        lanes = []
        for j, (z, a) in enumerate(zip(baseline, group, strict=True)):
            if a.arm in c.ARMS[1:]:
                part = {"motion": movement(z.observed, a.observed, torch.from_numpy(bank[arms[j]]))}
            else:
                part = {"control": differences(z.observed, a.observed)}
            if kind == "reverse":
                part["paired"] = c.compare(mixed[width - 1 - j].observed, a.observed)
            elif kind == "alone" and j == 1:
                part["paired"] = c.compare(mixed[j].observed, a.observed)
            lanes.append(part)
        record = {"lanes": lanes}
        if kind == "mixed":
            mixed = group
            record["original_bystander"] = c.compare(plain, mixed[0].observed)
            pair = {"zero": baseline[1].observed, "full": mixed[1].observed}
            record["hf"] = c.cross(ref, pair, (11, 12))
            if name in ones:
                record["singleton"] = c.cross(ones[name], pair, (11, 12))
                record["width_delta"] = {k: c.compare(ones[name][k], pair[k]) for k in pair}
        c.save(out, key + "_" + kind, record)
        verify_pack(name, arms, kind, record)
        if kind == "mixed":
            check(record["original_bystander"], fields(name), False)
        for k in ("hf", "singleton"):
            if k in record:
                diagnostics(record[k])
    return name, list(f.prompt), mixed[0].ids, mixed[0].marker.at


def stagger(driver: Driver, out: Path, inputs: dict, banks: dict) -> None:
    """One leading tool row. Only the two exempt suffix lengths change for common retirement."""
    base = []
    for arm in ("zero", "full"):
        group = [row(inputs["tool"], banks["tool"][0], arm)]
        for key in ("opening", "absent"):
            f = inputs[key]
            tokens = f.tokens + (driver.filler,) * (len(inputs["tool"].tokens) - 1 - len(f.tokens))
            group.append(row(replace(f, tokens=tokens), banks["short"][0], arm))
        driver.batch_run(group, stagger=True, series="stagger")
        require(group[0].fired == 1 and group[1].fired == group[2].fired == 0, "exempt_events")
        if arm == "zero":
            base = group
    record = {
        "tool": movement(
            base[0].observed, group[0].observed, torch.from_numpy(banks["tool"][0]["full"])
        ),
        "inactive": [
            c.compare(x.observed, y.observed) for x, y in zip(base[1:], group[1:], strict=True)
        ],
    }
    c.save(out, "stagger", record)
    verify_motion(record["tool"], fields("tool"))
    for part in record["inactive"]:
        check(part, fields("tool"))
    require(driver.mixed and driver.reused, "stagger_reuse")

    for key, occupied in zip(("opening", "absent"), group[1:], strict=True):
        solo = row(inputs[key], banks["short"][0], "zero")
        driver.batch_run([solo])
        delta = c.compare(occupied.observed, solo.observed)
        c.save(out, key + "_width", delta)
        check(delta, fields("tool"), False)
