"""§19.341. Reconstruct only from established supervision, reserve fresh outside draws."""

from __future__ import annotations

import json

import c2_balanced as c
import c2_balanced_weights as w
import c2_coupled_data as data
import c2_p1_model as model
import z_c2_coupled_build as prior
from c2_qual_data import require


def build() -> None:
    """Reject historical drift before saving the sole new input."""
    steps, _ = prior.schedule()
    spans = data.spans(*data.encode(model.load_tokenizer(), steps))
    for name, value in (("steps", steps), ("spans", spans)):
        require(json.loads((data.INPUT / f"{name}.json").read_text()) == value, "training drift")
    roles = w.groups(steps)
    require(sum("paid" in pair for pair in roles) == 51, "paired completions")
    prior.b.save(c.INPUT, c.roster())
    c.frozen()
    print(">> Reconstructed provenance, overlap, spans, paired execution and fresh reservation")


if __name__ == "__main__":
    build()
