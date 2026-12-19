"""§19.337. Three sequential residencies. Ephemeral CPU payloads never enter the journal."""

from __future__ import annotations

import importlib.metadata as md
import json
import multiprocessing as mp
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

from c2_gdn_dispatch import TABLE
from c2_gdn_phases import ERRORS, Journal, plan
from c2_layout_audit import STAGES, reconcile
from c2_qual_data import PIN, require
from c2_release_memory import free, release, verify
from z_c2_layout_check import RUN, SERVED_DIR


def write(name: str, obj: dict) -> None:
    with (RUN / (name + ".json")).open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=2)


def child(pipe: Any, stage: str, path: Path, payload: Any) -> None:
    """Never include prompts, exception messages or locals in failure reports."""
    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    log = Journal(RUN, stage)
    try:
        log.mark("imports")
        import torch

        ERRORS[torch.cuda.OutOfMemoryError] = "oom"
        from transformers import AutoTokenizer

        require(torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name(), "GPU")
        log.mark("tokenizer")
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        log.mark("worker")
        if stage == "serve":
            import c2_layout_worker as worker

            result = worker.run(path, RUN, tok, payload, log)
        else:
            import c2_public_hf as worker

            result = worker.run(path, RUN, tok, payload)
        log.mark("synchronize")
        torch.cuda.synchronize()
        stats = dict(
            peak=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            device=torch.cuda.get_device_properties(0).total_memory,
            oom=torch.cuda.memory_stats()["num_ooms"],
        )
        log.mark("transfer")
        pipe.send((result, stats))
        log.mark("done")
    except BaseException as exc:
        # A106. Keep all diagnostic work outside the success path. Even a
        # secondary import, classifier or filesystem failure must stop here.
        try:
            from c2_layout_faults import receipt

            record = receipt(log.phase, exc)
        except BaseException:
            record = {"phase": "unknown", "status": "failed", "faults": []}
        try:
            write(stage + "_failure", record)
        except BaseException:
            pass  # The independent phase journal remains available.
        raise SystemExit(1) from None
    finally:
        pipe.close()


def run() -> None:
    """Release the worker and verify reclamation before loading the next model."""
    require(
        sys.version_info[:2] == (3, 11)
        and resource.getrlimit(resource.RLIMIT_CORE)[0] == 0
        and len(Path("/proc/swaps").read_text().splitlines()) == 1,
        "transient environment",
    )
    path = Path(json.loads((RUN / "logs/models.json").read_text())["qwen35_4b"])
    require(path.name == PIN and path.is_dir(), "snapshot")
    versions = {k: md.version(k) for k in ("torch", "transformers", "peft", "vllm")}
    require(
        versions
        == dict(torch="2.13.0+cu129", transformers="5.17.0", peft="0.21.2", vllm="0.31.0+cu129"),
        "stack",
    )
    write("stack", dict(revision=PIN, versions=versions))
    os.environ.update(
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_BATCH_INVARIANT="0",
        VLLM_TUNED_CONFIG_FOLDER=str(TABLE.parent.resolve()),
        VLLM_LORA_ENABLE_DUAL_STREAM="0",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DISABLE_REQUEST_ID_RANDOMIZATION="1",
        VLLM_LOGGING_LEVEL="ERROR",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
    )
    require(not os.path.lexists(SERVED_DIR), "stale served path")
    supervise(mp.get_context("spawn"), path)


def supervise(ctx: Any, path: Path) -> None:
    """Never start the next residency before verifying this one's complete history."""
    payload = None
    for stage in STAGES:
        print(">> Public fixture", stage, flush=True)
        start = time.monotonic()
        before = free(start + 3)
        require(before > 0, "no free memory")
        recv, send = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=child, args=(send, stage, path, payload))
        proc.start()
        send.close()
        payload = stats = None
        try:
            payload, stats = recv.recv()
        finally:
            recv.close()
            proc.join()
            joined = time.monotonic()
            try:
                recovery = release(
                    RUN,
                    stage,
                    joined,
                    proc.exitcode,
                    before,
                    stats if payload is not None else None,
                )
            finally:
                proc.close()
        require(payload is not None and stats is not None, "payload")
        write(
            stage,
            dict(stats, stage=stage, before=before, seconds=time.monotonic() - start, **recovery),
        )
        verify(RUN, stage)
        rows = (RUN / (stage + "_phases.jsonl")).read_text().splitlines()
        require(
            [json.loads(x) for x in rows] == [{"phase": v} for v in plan(stage)]
            and not (RUN / (stage + "_failure.json")).exists(),
            "phase completion",
        )
        require(not os.path.lexists(SERVED_DIR), "served cleanup")
        print(">> Stable release", stage, recovery, flush=True)
    write("summary", reconcile(RUN))


if __name__ == "__main__":
    try:
        run()
    except BaseException as error:
        sys.exit("BAIL: public engineering " + ERRORS.get(type(error), "other"))
