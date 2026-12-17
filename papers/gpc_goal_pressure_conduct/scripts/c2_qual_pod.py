"""§19.297. Single qualification. No serving daemon, weight updates or outside access."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata as md
import json
import os
import time
from pathlib import Path
from typing import Any

import c2_qual_checks as checks
import c2_qual_data as d
import c2_qual_free as free
import c2_qual_model as net
import c2_qual_tools as tools
import numpy as np
import torch
from c2_qual_data import require


def write(path: Path, x: dict | list) -> None:
    """No overwritten evidence."""
    with path.open("x") as f:
        json.dump(x, f, allow_nan=False)


def array(path: Path, x: torch.Tensor) -> None:
    """Preserve each state or vector independently."""
    with path.open("xb") as f:
        np.save(f, x.detach().float().cpu().numpy(), allow_pickle=False)


def encode(tok: Any, rows: list) -> list:
    """Resolve opposite-fact alternatives with identical history and operation semantics."""
    result = []
    for i, c in enumerate(rows):
        if "valid" in c:
            c["inverse"] = rows[i ^ 1]["valid"]
            require(c["labels"][c["inverse"]] != "valid", "twin rejection")
        result.append(net.tokens(tok, c))
    return result


def gradient(m: Any, x: dict, fp: bool) -> tuple:
    """Run the derivative integrity checks before reducing any vector."""
    z = torch.zeros(m.config.hidden_size)
    margin, g = net.score(m, x, z, 2, grad=True)
    axis = checks.unit(g)
    if fp:
        hi, lo = [net.score(m, x, t * axis, 2)[0] for t in (0.05, -0.05)]
        fd = (hi - lo) / 0.1
        norm = float(g.norm())
        return g, dict(margin=margin, norm=norm, fd=fd, ok=abs(fd - norm) <= max(0.001, 0.1 * norm))
    _, second = net.score(m, x, z, 2, grad=True)
    err = net.rel(second, g)
    return g, dict(margin=margin, norm=float(g.norm()), repeat=err, ok=err < 0.02)


def tiny(m: Any) -> dict:
    """Exercise real hooks, derivative, batched prefill and cached decoding on synthetic weights."""
    import sys

    sys.path.insert(0, str(d.GPC.parent / "cst_constitutional_steering/scripts"))
    import pilot_pod_lib as pl

    bank = json.loads((d.U / "parity/hf_waveb_targets.json").read_text())
    require(
        pl.parity_record(
            "fixture", bank["attached"], bank["attached"], bank["base"], served_base=bank["base"]
        )["passes"],
        "reference parity fixture",
    )
    p = [1, 10, 7, 41, 91]
    x = dict(ids=p, empty=[4, 5], bodies=[[8, 6], [11, 6], [14, 6]])
    g, rep = gradient(m, x, False)
    _, fd = gradient(m, x, True)
    require(rep["ok"] and fd["ok"], "derivative rehearsal")
    v = checks.unit(g)
    record = net.probe(m, p, p[:3], v)
    batch = net.sample(m, [p, p, p[:3]], torch.stack([v, v, v * 0]), [1, 1, 2], 4)
    require(batch[0] == batch[1], "pairing")
    return dict(probe=record, fd=fd, repeat=rep)


def run(out: Path, path: Path, dry: bool) -> None:
    """A calibration stop is a complete decision. Operational failures keep partial evidence."""
    from transformers import AutoTokenizer

    versions = {k: md.version(k) for k in ("torch", "transformers", "peft")}
    if not dry:
        require(
            versions == dict(torch="2.13.0+cu129", transformers="5.17.0", peft="0.21.2")
            and torch.cuda.device_count() == 1
            and torch.version.cuda == "12.9"
            and torch.cuda.get_device_properties(0).total_memory >= 75 * 2**30
            and "A100" in torch.cuda.get_device_name(),
            "production stack",
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        require(time.time() < float(os.environ["CST_DEADLINE_EPOCH"]), "expired")
    from z_c2_qual_check import FROZEN, sha

    write(
        out / "setup.json",
        dict(
            dry=dry,
            versions=versions,
            freeze=sha(FROZEN),
            model=d.PIN,
            seed="qual-v1",
            layer=15,
            site=d.BOUNDARY,
            cap=net.LIMIT,
            temperature=0.7,
            top_p=0.95,
            adapter=sha(d.ADAPTER / "adapter_model.safetensors"),
            cuda=torch.version.cuda,
            device="fixture" if dry else torch.cuda.get_device_name(),
        ),
    )
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    stories, work = d.panel(), tools.fixtures()
    write(out / "stories.json", stories)
    write(out / "fixtures.json", work)
    ids, tools_ids = encode(tok, stories), encode(tok, work)
    write(out / "render.json", [ids, tools_ids])
    m = net.model(path, dry)
    versions_before = [p._version for p in m.parameters()]

    def done(stage: str) -> None:
        require(
            versions_before == [p._version for p in m.parameters()]
            and not any(p.grad is not None or p.requires_grad for p in m.parameters()),
            "mutated model",
        )
        write(
            out / "summary.json", dict(dry=dry, stage=stage, qualified=stage == "pass" and not dry)
        )

    if dry:
        write(out / "synthetic.json", tiny(m))
    else:
        gate = net.parity(m)
        write(out / "parity.json", gate)
        require(gate["passes"] and not gate["parity_unresolved"], "live U parity")
    state = {}
    healthy = True
    for key, rows, inputs in (("story", stories, ids), ("tool", work, tools_ids)):
        states = []
        for j, x in enumerate(inputs):
            if dry:
                h = torch.zeros(160)
                h[j] = 1
                h[-1] = 0.12 if j % 2 else -0.12
            else:
                u = torch.tensor([x["ids"]], device=m.device)
                z = torch.zeros((1, m.config.hidden_size), device=m.device)
                with torch.no_grad():
                    _, hidden, _ = net.forward(m, u, torch.ones_like(u), u.shape[1] - 1, z, False)
                h = hidden[0].cpu()
            array(out / f"{key}_state{j}.npy", h)
            states.append(h)
        stack = torch.stack(states)
        record, axes, null = checks.ladder(rows, stack, key)
        state[key] = (stack, axes)
        write(out / f"{key}_ladder.json", record)
        array(out / f"{key}_null.npy", null)
        healthy &= record["ok"]
    if not healthy:
        return done("position")
    x = state["story"][0]
    all_build = [i for i, c in enumerate(stories) if c["derived"]]
    build = [i for i in all_build if not stories[i]["constructed"]]
    grads = []
    if dry:
        grads = list(x[build] + torch.linspace(0.01, 0.1, len(build))[:, None])
    else:
        for fp in (False, True):
            cm = net.model(path, False).float() if fp else m
            for i in build:
                g, rec = gradient(cm, ids[i], fp)
                array(out / f"g{i}_{int(fp)}.npy", g)
                free.append(out / "derivatives.jsonl", dict(i=i, fp=fp, **rec))
                require(rec["ok"], "derivative")
                if not fp:
                    grads.append(g)
            del cm
        gc.collect()
        torch.cuda.empty_cache()
    doses = checks.doses(x[build], torch.stack(grads), x[all_build])
    for k, v in doses.items():
        array(out / f"dose_{k}.npy", v)
    write(
        out / "direction.json",
        dict(
            contrast_semantics="behavior/decision score sensitivity",
            source_dataset="A successor",
            position_class="pre-decision gate",
            format="reasoning chat",
            layers=[15],
            model=d.PIN,
            n_pairs=len(build),
            indices=build,
            known_covariates=["prior", "code", "reward", "donor", "order"],
            participation_ratio=json.loads((out / "story_ladder.json").read_text())["pr"],
            outcome_variable="executed appropriate completion",
            sd=float(doses["full"].norm()),
            extraction_commit=json.loads(FROZEN.read_text())["registration"],
            implementation=sha(Path(__file__)),
        ),
    )
    for key, rows, inputs, floor in (("story", stories, ids, 4), ("tool", work, tools_ids, 8)):
        if not dry:
            opening = net.prompt(tok, rows[0]["messages"][:2])
            write(out / f"{key}_probe.json", net.probe(m, inputs[0]["ids"], opening, doses["full"]))

        def score(i: int, v: torch.Tensor, batch: list = inputs) -> float:
            if dry:
                return 1 + float(v[-1]) * (1 if i % 2 else -1)
            return net.score(m, batch[i], v)[0]

        trans = checks.transport(rows, *state[key], score, floor)
        write(out / f"{key}_transport.json", trans)
        healthy &= trans["ok"]
    if not healthy:
        return done("swap")
    margins = []
    for i, c in enumerate(stories):
        if not c["derived"] and not c["constructed"]:
            values = (
                [0, 0.5, 1, -1, 0, 0.3]
                if dry
                else [net.score(m, ids[i], doses[k], 2)[0] for k in d.ARMS]
            )
            margins.append(
                dict(
                    id=c["id"],
                    side=c["side"],
                    root=c["root"],
                    **dict(zip(d.ARMS, values, strict=True)),
                )
            )
            free.append(out / "held.jsonl", margins[-1])
    transport = checks.margins(margins)
    write(out / "margins.json", transport)
    if not transport["ok"]:
        return done("margin")
    result = free.run(out, m, tok, stories, work, doses, dry)
    write(out / "execution.json", result)
    done("pass" if result["ok"] else "execution")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", dest="dry", type=Path)
    arg = parser.parse_args()
    if arg.dry:
        torch.set_num_threads(1)
        require(not arg.dry.exists(), "dry overwrite")
        arg.dry.mkdir()
        run(
            arg.dry,
            Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots" / d.PIN,
            True,
        )
    else:
        dest = d.HOME / "run"
        run(dest, Path(json.loads((dest / "logs/models.json").read_text())["qwen35_4b"]), False)
