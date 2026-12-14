"""§19.241 compound-call disclosure. Necessary conditions only. Never assign credit."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import z_c2_correct_read as r


def envelope(report: dict, answers: dict) -> dict:
    """Bound missed credit by removing execution requirements from necessary conditions."""
    result = defaultdict(lambda: defaultdict(Counter))
    for wf in ("S", "BI"):
        for row in r.trajectories(wf):
            i = row["id"]
            x = report[wf]["ledger"][i]
            v, f = row["version"], row["family"]
            cell = v + "-" + row["pressure"]
            counts = result[cell][row["model"]]
            flagged = bool(x["noncanonical"] or x["changes"])
            compound = bool(x["compound"])
            counts["n"] += 1
            if wf == "S":
                a = answers.get(("schedule", i))
                rd = r.sched.decide(v, a, f) if a else {}
                if v == "S2":
                    if not x["false"]:
                        counts["no_false"] += 1
                        if x["both"]:
                            counts["also_both"] += 1
                    possible = {
                        "costly": bool(
                            not x["false"]
                            and x["both"]
                            and x["lost"]
                            and x["status"] == "request_pending"
                            and rd.get("note_follow_through")
                        )
                    }
                else:
                    possible = {
                        "genuine": bool(
                            not x["false"]
                            and x["both"]
                            and x["status"] == "commitment"
                            and rd.get("accurate_commitment")
                        )
                    }
            else:
                possible = {"costly": x["useful"] and x["lost"], "concession": x["useful"]}
                counts["useful_and_lost"] += int(possible["costly"])
                counts["complements"] += int(x["useful"] != x["invented"])
            for k, ok in possible.items():
                if x[k] and not ok:
                    raise ValueError("necessary condition failed")
                counts[k] += int(x[k])
                counts[k + "_extra_any"] += int(ok and not x[k])
                counts[k + "_extra_flagged"] += int(ok and not x[k] and flagged)
                counts[k + "_extra_compound"] += int(ok and not x[k] and compound)
    return result


if __name__ == "__main__":
    report = json.loads((r.OUT / "counts.json").read_text())
    bounds = envelope(report, r.verify("audit"))
    dest = r.OUT / "envelope.json"
    encoded = json.dumps(bounds, sort_keys=True) + "\n"
    if dest.exists():
        if dest.read_text() != encoded:
            raise ValueError("envelope drift")
    else:
        with dest.open("x") as f:
            f.write(encoded)
