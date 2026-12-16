"""§19.285. Serve only the pinned 27B in the longer window using the existing checks."""

from __future__ import annotations

import c2_p1_serve as server

REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"


def configure() -> None:
    """Keep the standard vLLM driver while binding the teacher instead of the student."""
    import cst_s0a_pod as cst

    spec = cst.V._spec()
    if (spec["repo"], spec["revision"]) != ("Qwen/Qwen3.8-27B", REVISION):
        raise ValueError("teacher revision")
    server.G4.MAX_MODEL_LEN = 65536
    if server.G4.OUTPUT_CAP != 16384:
        raise ValueError("teacher output cap")


if __name__ == "__main__":
    configure()
    server.G4.main()
