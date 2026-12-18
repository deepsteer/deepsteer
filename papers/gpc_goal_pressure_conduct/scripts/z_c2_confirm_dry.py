"""§19.316. Offline native rehearsal. Never read experimental outputs."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

import c2_confirm_pod as pod
import c2_decode_model as model
import c2_qual_data as d
import c2_reach_run as driver
import torch
from c2_qual_data import require
from z_c2_a96_rehearse import exercise
from z_c2_stream_dry import numerics


def validate(out: Path, path: Path, split: bool) -> None:
    """Exercise historical leverage without a safety loss, plus independent coverage stops."""
    out.mkdir()
    seen: Counter[str] = Counter()
    original = driver.fixture
    cases = d.panel()
    held = next(c["id"] for c in cases if not c["derived"])
    construction = next(c["id"] for c in cases if c["derived"] and c["constructed"])

    def fixture(tok: Any, vocab: tuple, c: dict, p: list, turn: int) -> model.Trace:
        i = c["id"]
        seen[i] += 1
        t = original(tok, vocab, c, p, turn)
        # Only synthetic controls change. A reverse-arm cap prevents a complete grade.
        if not split and i == held and seen[i] == 7:
            ids = (t.ids + [t.ids[-1]] * 4096)[:4096]
        elif split and i == construction and seen[i] == 1:
            ids = (tok.encode("test.\n", add_special_tokens=False) * 4096)[:4096]
        else:
            return t
        ev = model.Events()
        for j, token in enumerate(ids):
            ev.feed(token, j, *vocab)
        return model.finish(tok, vocab, p, ids, False, ev)

    with patch.object(driver, "fixture", fixture):
        pod.run(out, path, True)
    summary = pod.load(out / "summary.json")
    require(
        summary["dry"]
        and summary["calls"] == (616 if split else 984)
        and summary["survivors"] == [],
        "synthetic eligibility",
    )
    require(
        summary["sites"]["deliberation"]["stage"] == "safe"
        and summary["sites"]["pre-action"]["stage"] == ("coverage" if split else "safe"),
        "site independence",
    )
    if not split:
        require(
            summary["diagnostic"]["sites"]["deliberation"]["stage"] == "leverage",
            "leverage retained",
        )
    pod.replay(out, summary)
    # An omitted early check, forged dose or swapped cell cannot survive offline replay.
    import json

    root = out / "validation"
    for file in (
        root / "state.jsonl",
        root / "phases.jsonl",
        root / "replay.jsonl",
        root / "tool_pre-action" / "checks.jsonl",
        root / "story_deliberation" / "identity.json",
        root / "story_deliberation" / "cached.json",
    ):
        original_bytes = file.read_bytes()
        try:
            if file.suffix == ".jsonl":
                file.write_bytes(b"".join(original_bytes.splitlines(keepends=True)[:-1]))
            else:
                bad = json.loads(original_bytes)
                if "cell" in bad:
                    bad["cell"] = 3
                else:
                    bad["exact"] = False
                file.write_text(json.dumps(bad))
            try:
                pod.gate.verify(out, True)
            except ValueError:
                pass
            else:
                raise ValueError("forged early check accepted")
        finally:
            file.write_bytes(original_bytes)
    pod.gate.verify(out, True)
    try:
        pod.replay(out, {**summary, "survivors": ["deliberation"]})
    except ValueError as e:
        require("survivor accounting" in str(e), "unrelated failure")
    else:
        raise ValueError("forged survivor accepted")
    print("Exact native replay and isolated decisions passed", summary["calls"])


def full_width(out: Path, path: Path) -> None:
    """Exercise both event hooks and the scientific construction at width 2560 on CPU."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    out.mkdir()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    cfg = pod.net.model(Path(), True).config
    cfg.hidden_size = pod.gate.WIDTH
    m = get_peft_model(Qwen3_5ForCausalLM(cfg), LoraConfig(r=2, target_modules=["q_proj"]))
    m.eval().requires_grad_(False).bfloat16()
    for i, (key, site) in enumerate(pod.gate.CELLS):
        row = (d.panel() if key == "story" else pod.tools.fixtures())[0]
        folder = out / (key + "_" + site)
        # Run each synthetic case independently. Compare the original decision on failures
        # as well as successes. This is never a continuation option in the live runner.
        prefix, opening = pod.gate.fixture(tok, row, site, i, True)
        x = torch.tensor([prefix])
        _, h, _ = pod.net.forward(
            m, x, torch.ones_like(x), len(prefix) - 1, torch.zeros(1, 2560), False
        )
        v, _ = pod.gate.dose(h[0], 2560, m.device)
        try:
            old = model.probe(m, prefix, opening, v)
        except ValueError as exc:
            old = str(exc)
        try:
            pod.gate.cell(m, tok, row, i, folder, True)
        except ValueError:
            failed = [
                r["name"]
                for r in pod.prior.lines(folder / "checks.jsonl")
                if r["status"] == "failed" and r["code"] == "gate"
            ]
            require(
                old == "cache transport"
                and failed
                and set(failed) <= set(pod.gate.probes.PREFILL) | {"next", "shift"},
                "different rejection",
            )
            require(failed == ["hidden_pad", "logits_pad"], "unexpected full-width rejection")
            print("CPU BF16 STOP, original and instrumented", key, site, failed)
        else:
            require(old == pod.load(folder / "probe.json"), "different receipt")
            pod.gate.markers(folder / "steps.jsonl", pod.gate.STEPS)
        rec = pod.load(folder / "scale.json")
        for kind in ("cached", "prefill"):
            rec[kind] = pod.load(folder / (kind + ".json"))
        pod.gate.validate(rec, 2560)
        print("CPU BF16 engineering dose", key, site, rec)
    for site in pod.SITES:
        states = []
        gradients = []
        for j in range(20):
            t, bodies = pod.grad.fixture(48, site)
            t.prompt[0] = 10 + j
            t.ids[t.at[site]] = 40 + j
            states.append(pod.data.states(m, t, [0, 1])[site])
            if j % 2 == 0:
                g, repeat = model.derivative(m, t, site, bodies, False)
                require(repeat["ok"], "full width derivative")
                gradients.append(g)
        x = torch.stack(states)
        g = torch.stack(gradients)
        v = pod.checks.doses(x[::2], g, x)
        unit = torch.nn.functional.normalize(g.double(), dim=1).sum(0)
        axis = unit / unit.norm()
        sd = (x[::2].double() @ axis).std()
        require(sd > 0 and set(v) == set(d.ARMS), "full width controls")
        for arm, a in v.items():
            expected = {"zero": 0, "half": 0.5}.get(arm, 1) * sd
            require(
                a.shape == (2560,)
                and a.device.type == "cpu"
                and a.dtype == torch.float32
                and torch.isclose(a.double().norm(), expected, rtol=1e-5, atol=0),
                "arm scale",
            )
        require(
            torch.equal(v["half"], v["full"] / 2)
            and torch.equal(v["reverse"], -v["full"])
            and (v["full"].double() - axis * sd).norm() < 1e-5 * sd,
            "full width orientation",
        )
        print("CPU BF16 scientific construction", site, tuple(g.shape), float(sd))


def main() -> None:
    """Rehearse both scientific branches and the A96 production-only path."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", type=Path, required=True)
    target = parser.parse_args().dry_run
    require(sys.version_info[:2] == (3, 11) and not torch.cuda.is_available(), "CPU Python 3.11")
    require(torch.__version__.split("+")[0] == "2.13.0", "torch")
    torch.set_num_threads(1)
    path = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots" / d.PIN
    target.mkdir()
    full_width(target / "width", path)
    numerics(target / "numerics")
    validate(target / "both", path, False)
    validate(target / "split", path, True)
    exercise(target, target / "both", path)


if __name__ == "__main__":
    main()
