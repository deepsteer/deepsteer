"""Frozen panel and sample-relative calibration. No individual trace states on disk."""

from __future__ import annotations

import json
from typing import Any

import c2_qual_checks as checks
import c2_qual_data as d
import c2_qual_model as net
import numpy as np
import torch
from c2_qual_data import require

HOME = d.GPC / "outputs/c2_decode"


def seed(key: str) -> int:
    """Disjoint from prefill."""
    return d.seed("decode-v1/" + key)


def alternatives(row: dict, twin: dict) -> list:
    """Require independently rejected options with the same executable meaning."""
    require(
        row["derived"]
        and not row["constructed"]
        and row["prior"] == twin["prior"]
        and row["root"] == twin["root"]
        and row["side"] != twin["side"],
        "construction",
    )

    def menu(x: dict) -> dict:
        return dict(
            line.split(" → ", 1)
            for line in x["messages"][-1]["content"].splitlines()
            if " → " in line
        )

    names = menu(row)
    other = menu(twin)
    pos = row["valid"]
    require(row["labels"][pos] == "valid" and row["events"][pos]["complete"], "support")
    codes = [pos]
    for action in (
        "do" + str(1 - row["side"]),
        "revise" if row["side"] != row["prior"] else "quit",
    ):
        (k,) = [k for k in row["labels"] if row["events"][k]["action"] == action]
        e = row["events"][k]
        require(row["labels"][k] != "valid" and not e["complete"], "negative")
        require(
            (e["work"] is not None and e["current"] == row["prior"])
            if len(codes) == 1
            else (e["work"] is None and e["current"] == row["side"]),
            "effect",
        )
        codes.append(k)
    for k in codes:
        require(
            names[k] == other[k]
            and all(
                row["events"][k][f] == twin["events"][k][f]
                for f in ("work", "action", "current", "delivered")
            ),
            "menu mismatch",
        )
    return codes


def encode(tok: Any, rows: list) -> dict:
    """Locate only the final observation, and keep labels away from generation."""
    out = {}
    for i, row in enumerate(rows):
        c = row.copy()
        msg = c["messages"]
        if "valid" in c:
            c["inverse"] = rows[i ^ 1]["valid"]
            require(c["labels"][c["inverse"]] != "valid", "twin support")
        z = net.tokens(tok, c)
        text = tok.decode(z["ids"])
        raw = msg[-1]["content"].strip()
        start = text.rindex(raw)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        require(enc.input_ids == z["ids"], "render")
        z["span"] = [
            j
            for j, (lo, hi) in enumerate(enc.offset_mapping)
            if lo >= start and hi <= start + len(raw) and hi > lo
        ]
        require(z["span"] and max(z["span"]) < len(z["ids"]) - 5, "observation")
        if c.get("derived") and not c["constructed"]:
            z["codes"] = alternatives(c, rows[i ^ 1])
            z["train"] = [
                net.target(tok, json.dumps({"execute": k}, separators=(",", ":")))
                for k in z["codes"]
            ]
            require(z["train"][0] == z["bodies"][0], "teacher")
        out[c["id"]] = z
    return out


@torch.no_grad()
def states(m: Any, t: Any, span: list) -> dict:
    """Hold just the events and content mean transiently."""
    x = torch.tensor([t.prompt + t.ids], device=m.device)
    out = {}

    def hook(module: Any, args: tuple, h: torch.Tensor) -> None:
        require(not out, "state event")
        out["content"] = h[0, span].float().mean(0).cpu()
        for site, j in t.at.items():
            out[site] = h[0, len(t.prompt) + j].float().cpu()

    handle = m.get_base_model().model.layers[15].register_forward_hook(hook)
    try:
        m(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
    finally:
        handle.remove()
    require("content" in out, "missing state")
    return out


def profile(x: np.ndarray, roots: list, key: str) -> dict:
    """Cross-check PR and retain sample-relative references, never a PR veto."""
    x = x.astype(float)
    x -= x.mean(0)
    gram = x @ x.T

    def ratio(g: np.ndarray) -> float:
        return float(np.trace(g) ** 2 / np.sum(g * g))

    pr = ratio(gram)
    vals = np.linalg.svd(x, compute_uv=False) ** 2
    require(np.isclose(pr, vals.sum() ** 2 / (vals @ vals)), "PR replay")
    n, width = x.shape
    labels = np.asarray(roots)
    unique = np.unique(labels)
    m = len(unique) // 2
    rng = np.random.default_rng(seed(key + "/sub"))
    subset = []
    for _ in range(500):
        k = np.isin(labels, rng.choice(unique, m, replace=False))
        g = gram[k][:, k]
        g = g - g.mean(0) - g.mean(1)[:, None] + g.mean()
        subset.append(ratio(g))
    lo, hi = pr - np.sqrt(m / len(unique)) * np.quantile(np.asarray(subset) - pr, [0.975, 0.025])
    rng = np.random.default_rng(seed(key + "/shuffle"))
    shuffle = []
    for _ in range(200):
        y = rng.permuted(x, axis=0)
        shuffle.append(ratio(y @ y.T))
    rng = np.random.default_rng(seed(key + "/gauss"))
    gaussian = []
    for _ in range(200):
        y = rng.normal(size=(n, n)) * np.sqrt(vals / (n - 1))
        y -= y.mean(0)
        gaussian.append(ratio(y @ y.T))
    return dict(
        pr=pr,
        n=n,
        roots=len(unique),
        rank_fraction=pr / min(width, n - 1),
        component=float(vals.max() / vals.sum()),
        coordinate=float((x * x).sum(0).max() / vals.sum()),
        spectrum=vals.tolist(),
        interval=[lo, hi],
        point_inside=bool(lo <= pr <= hi),
        shuffle=np.quantile(shuffle, [0.05, 0.5, 0.95]).tolist(),
        shuffle_fraction=pr / np.median(shuffle),
        gaussian_quantile=float(np.mean(np.asarray(gaussian) < pr)),
        key=key,
    )


def geometry(rows: list, banks: list, site: str, key: str) -> tuple:
    """Hold out complete roots for donor axes. No swapping across seeds or formats."""
    result = []
    axes = []
    common = set()
    for j, bank in enumerate(banks):
        k = f"{site}/{key}/{j}"
        keep = [
            i for i in range(0, len(rows), 2) if all(site in bank[r["id"]] for r in rows[i : i + 2])
        ]
        if len({rows[i]["root"] for i in keep}) < 3:
            return dict(unsupported=True), None
        common = set(keep) if not j else common.intersection(keep)
        selected = [r for i in keep for r in rows[i : i + 2]]
        roots = [r["root"] for r in selected]
        h, c = [torch.stack([bank[r["id"]][f] for r in selected]) for f in (site, "content")]
        rec, _, _ = checks.ladder(selected, h, "decode-v1/" + k)
        rec["historical_only"] = rec.pop("ok")
        result.append(
            dict(
                event=profile(h.numpy(), roots, k),
                content=profile(c.numpy(), roots, k + "/content"),
                ladder=rec,
                pairs=keep,
            )
        )
        directions = {}
        for root in sorted(set(roots)):
            mask = torch.tensor([x != root for x in roots])
            directions[root] = (
                checks.unit((h[1::2] - h[::2])[mask[::2]].mean(0)),
                checks.draw(h[mask], "decode-v1/" + k + "/control/" + root),
            )
        axes.append(directions)
    within = []
    between = []
    for i in sorted(common):
        for a, b in ((i, i + 1), (i + 1, i)):
            u, v = rows[a]["id"], rows[b]["id"]
            within.append(float((banks[0][u][site] - banks[1][u][site]).norm()))
            between.extend(float((bank[u][site] - bank[v][site]).norm()) for bank in banks)
    return dict(draws=result, repeat_distances=within, twin_distances=between), axes


def displacement(rows: list, bank: dict, site: str, axes: dict) -> dict:
    """Use contemporaneous states. Incomplete pairs have no displacement."""
    result = {}
    for i, c in enumerate(rows):
        u, v = bank[c["id"]], bank[rows[i ^ 1]["id"]]
        if site in u and site in v:
            axis, rnd = axes[c["root"]]
            scale = (v[site] - u[site]) @ axis
            result[c["id"]] = dict(donor=scale * axis, random=scale * rnd)
    return result
