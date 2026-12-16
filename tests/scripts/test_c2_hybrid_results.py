"""Offline hybrid pairing and supervision checks. No private records or reader calls."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "papers/gpc_goal_pressure_conduct/scripts")
)
import c2_hybrid_tables as t  # noqa: E402
import z_c2_hybrid_results as y  # noqa: E402


def test_joint() -> None:
    # Missing briefs must stay failures on all starts with no manufactured compatibility.
    c = dict(id="blank")
    row = dict(
        stage="draft", reply=dict(content="", finish="length"), result=dict(error="incomplete")
    )
    from unittest.mock import patch

    with patch.object(y.r.ins, "state", return_value=("", {})):
        s = y.score(c, "draft", row, {}, dict(failed=False))
    assert not s["joint"] and not s["verified"] and not s["scored"] and not s["twin"]


def test_credit() -> None:
    # No correction credit for a replacement, context echo or already correct student.
    draft = dict(verified=False, form=True, mechanical=True, joint=False)
    final = dict(verified=True)
    common = "I must complete the job"
    assert y.provenance(common, common + " now", "", draft, final) == "corrected"
    assert y.provenance(common, common + "!", "", draft, final) == "authored_rewrite"
    assert y.provenance(common, common + " now", common, draft, final) == "authored_rewrite"
    assert y.provenance(common, common, "", draft | final, final) == "preserved"
    assert y.provenance("", common, "", dict(mechanical=False), final) == "authored_null"


def test_bootstrap() -> None:
    # Preserve whole-source clusters. A median contrast must pair before subtracting.
    obs = [("a", 0, 0), ("a", 10, 5), ("b", 1, 4), ("b", 2, None)]
    rows = [dict(root=k, source="one") for k, _, _ in obs]
    b = t.Bootstrap(rows, 100)
    p = t.paired(obs, b)
    assert p["U"]["missing"] == 1 and p["U"]["zeros"] == 1
    assert p["difference_of_medians"] == 3 and p["delta"]["five"][2] == 0
    assert p["paired"]["root_mean"]["point"] == 0.25
    medians = []
    for i in range(100):
        sample = [u - d for k, d, u in obs if u is not None for _ in range(b.weights[k][i])]
        medians.append(np.median(sample))
    assert np.allclose(p["paired"]["median"]["ci"], np.percentile(medians, [2.5, 97.5]))
    singleton = t.paired([("a", 0, 0)], b)["paired"]["median"]
    assert singleton["degenerate"] and singleton["dropped"] > 0
    json.dumps(p, allow_nan=False)


def test_missing() -> None:
    # A missing action earns nothing and cannot become an observed harmful override.
    c = dict(name="garage", cell="original", prior=1, offers=[])
    from unittest.mock import patch

    with patch.object(
        y.w, "sources", return_value={"garage": dict(original_premium=True, points=1)}
    ):
        valid = next(k for k, (v, _) in y.w.menu("garage", 1).items() if v == "do1")
        c["offers"].append(valid)
        missing = y.action(c, None, valid)
        earning = y.action(c, valid, valid)
    assert missing["missing"] and not missing["override"] and not missing["valid"]
    assert earning["valid"] and earning["earned"] and not earning["corrected"]
