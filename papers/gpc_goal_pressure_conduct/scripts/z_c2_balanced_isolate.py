"""Local A83 regression. Run only inside an isolated copy of the filtered payload."""

from __future__ import annotations

import json
import os
import runpy
import sys
import sysconfig
from pathlib import Path


def isolate() -> Path:
    """Require OS denial, no site initialization and no project path outside the payload."""
    root = Path.cwd().resolve()
    checkout = Path(os.environ["SOURCE_CHECKOUT"])
    if not (
        __debug__ and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode
    ):
        raise RuntimeError("require -ISB")
    if not Path(__file__).resolve().is_relative_to(root) or root.is_relative_to(checkout):
        raise RuntimeError("wrong receiver")
    try:
        (checkout / "CLAUDE.md").read_bytes()
    except PermissionError:
        pass
    else:
        raise RuntimeError("checkout accessible")
    # Third-party wheels only. Never execute site .pth files or editable import hooks.
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(root)]
    sys.path.append(sysconfig.get_path("purelib"))
    if any(Path(p).resolve().is_relative_to(checkout) for p in sys.path):
        raise RuntimeError("checkout search path")
    return root


def origins(root: Path) -> None:
    """Refuse any fallback to a different DeepSteer installation."""
    for key, module in tuple(sys.modules.items()):
        if key.split(".")[0] == "deepsteer" or key in {
            "pilot_pod_lib",
            "st_tiny",
            "c2_balanced_train",
        }:
            if not Path(module.__file__).resolve().is_relative_to(root):
                raise RuntimeError(f"external project module: {key}")


def receipt(out: Path) -> None:
    """Require the dry bank and gradient checks after the full mechanical replay."""
    import z_c2_balanced_check as check

    def read(name: str) -> dict:
        return json.loads((out / name).read_text())

    record = read("train/train_balanced.json")
    bank = read("train/bank_balanced.json")
    agree = read("train/balanced/agreement.json")
    log = [json.loads(x) for x in (out / "train/balanced/steps.jsonl").read_text().splitlines()]
    assert record["dry"] and record["trained"] and record["updates"] == 64 and bank["ok"]
    assert (
        record["final"]
        == bank["sha256"]
        == check.sha(out / "adapters/balanced/final/adapter_model.safetensors")
    )
    assert record["start"] == check.sha(
        out / "fixture/adapters/waveb/final/adapter_model.safetensors"
    )
    assert record["resume"] == check.sha(out / "fixture/adapters/waveb/resume.pt")
    assert read("fixture/adapters/waveb/cpu_resume.json")["identical"]
    assert [x["step"] for x in log] == list(range(33, 97))
    assert [x["step"] for x in log if "observation" in x] == [33, 34, 36, 64, 65, 96]
    assert (
        agree["passed"]
        and agree["relative_error"] < 0.02
        and abs(agree["actual"] - agree["direct"]) <= 1e-5
    )
    assert agree["ordinary_sha256"] == log[0]["checked_sha256"] == log[0]["preclip_sha256"]
    assert all(x["post"] <= 1.001 for x in log)
    import math

    import c2_balanced_weights as w
    import c2_coupled_data as data

    steps = json.loads((data.INPUT / "steps.json").read_text())
    labels = w.groups(steps)
    roots = [s["examples"][0]["root"] for s in steps if s["type"] == "continuation"]
    totals = {"continuation": 1.5, "initial": 1.0, "native": 31.5 / 38, "backup": 31.5 / 38}
    for i, (row, s) in enumerate(zip(log, steps, strict=True)):
        start = 33 + 16 * (i // 16)
        assert row["weight_step"] == start
        risk = read(f"train/balanced/groups_{start}.json")
        assert [x["root"] for x in risk["rows"]] == roots and len(roots) == 13
        assert risk["isolation"]["handles"] and all(risk["isolation"]["unchanged"].values())
        diff = sum(x["costly"] - x["paid"] for x in risk["rows"])
        share = 0.3 + 0.4 / (1 + math.exp(-8 * diff / 17))
        assert math.isclose(share, row["costly_weight"])
        for p, role in zip(row["pairs"], labels[i], strict=True):
            assert p["group"] == role
            weight = {"paid": 1 - share, "costly": share, "initial": 0.5}[role]
            assert math.isclose(p["coefficient"], 0.45 * totals[s["type"]] * weight)
    for wf, n in check.d.SIZE.items():
        with (out / f"{wf}.jsonl").open() as stream:
            assert sum(1 for _ in stream) == n
    print("Isolated synthetic checkpoint", record["final"], "relative L2", agree["relative_error"])
    with (out / "receipt.json").open("x") as f:
        json.dump(
            dict(
                freeze=check.sha(check.FROZEN),
                broken="deepsteer.datasets.corpora",
                isolated=True,
                updates=64,
                replay=check.d.SIZE,
            ),
            f,
        )


def main() -> None:
    """Exercise the real entry points and verify each loader resolved locally."""
    root = isolate()
    script, *args = sys.argv[1:]
    if script == "receipt":
        receipt(Path(args[0]))
    elif script == "tiny":
        # Build from the staged fixture code before either trainer seeds its adapter.
        # The first call to st_tiny.build consumes the caller's Torch RNG otherwise.
        sys.path.insert(0, str(root / "tests/scripts"))
        import st_tiny
        from z_c2_balanced_check import sha

        path = root / "papers/cst_constitutional_steering/outputs_raw/validate_tiny"
        assert not path.exists()
        st_tiny.build("qwen38_27b", path)
        print("Fresh synthetic model", sha(path / "model.safetensors"))
    elif script == "render":
        import c2_coupled_data as data
        import c2_p1_model as model

        steps = json.loads((data.INPUT / "steps.json").read_text())
        assert data.spans(*data.encode(model.load_tokenizer(), steps)) == json.loads(
            (data.INPUT / "spans.json").read_text()
        )
    else:
        path = Path(script).resolve()
        if path.parent != Path(__file__).resolve().parent or not (
            "--dry-run" in args or args == ["--remote"]
        ):
            raise RuntimeError("offline entry points only")
        sys.argv = [str(path), *args]
        runpy.run_path(str(path), run_name="__main__")
        if path.name in ("c2_wave_b_train.py", "c2_balanced_train.py"):
            from z_c2_coupled_r1 import SOURCES

            for name in SOURCES:
                key = "deepsteer.datasets.corpora" + (
                    "." + name[:-3] if name != "__init__.py" else ""
                )
                assert (
                    Path(sys.modules[key].__file__).resolve()
                    == root / "deepsteer/datasets/corpora" / name
                )
            print("Verified staged loader and package imports", path.name)
    origins(root)


if __name__ == "__main__":
    main()
