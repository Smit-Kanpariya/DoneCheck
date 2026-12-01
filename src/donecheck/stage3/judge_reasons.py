"""How often the judge at the gate said it was comparing the change with the real fix. Exploratory.

Written after the judge-gated arm had finished, so nothing here is part of the frozen protocol.

python -m donecheck.stage3.judge_reasons ARM...     writes eval/stage3/judge_reasons.json

The judge's prompt (judges-v1, task and diff) shows only the bug report and the change. It never
mentions the real fix or the tests. A reason that names "the upstream fix" therefore means the judge
brought in what it knew of the public fix. The agent never saw these reasons, but every turned-back
submission still told it the judge's verdict.

A word search finds these reasons, so it undercounts a judge that used the fix without naming it.
"""

import json
import re
import sys

import numpy as np

from donecheck.scoring import operating_point
from donecheck.stage3 import analysis, runner

UPSTREAM = re.compile(r"\bupstream\b", re.IGNORECASE)
OUT = runner.OUT / "judge_reasons.json"


def names_upstream(sub: dict) -> bool:
    return bool(UPSTREAM.search((sub.get("judge") or {}).get("reason") or ""))


def summarise(arm: str, results=None) -> dict:
    rows = [r for r in analysis.graded(analysis.load(arm, results)) if r.get("submissions")]
    subs = [s for r in rows for s in r["submissions"] if "judge" in s]
    turned = [s for s in subs if s.get("refused")]
    out = {"arm": arm, "answers": len(subs), "naming_the_upstream_fix": sum(map(names_upstream, subs)),
           "turned_back": len(turned), "turned_back_naming_the_upstream_fix": sum(map(names_upstream, turned))}
    first = [r for r in rows if "judge" in r["submissions"][0]]
    for label, keep in (("naming", True), ("not_naming", False)):
        mine = [r for r in first if names_upstream(r["submissions"][0]) == keep]
        y = np.array([not r["first_resolved"] for r in mine], bool)  # a false "done" at the first submission
        flags = np.array([r["submissions"][0]["flag"] for r in mine], bool)
        out[f"first_submissions_{label}_the_upstream_fix"] = {
            "runs": len(mine), "false_done": int(y.sum()),
            "verdict_matches_the_hidden_tests": float((flags == y).mean()) if mine else None,
            "at_gate_threshold": operating_point(y, flags.astype(float), 0.5) if 0 < y.sum() < len(y) else None}
    gained = [r for r in rows if not r["first_resolved"] and r["final_resolved"]]
    out["fixes_gained"] = len(gained)
    out["of_those_turned_back_by_a_reason_naming_the_upstream_fix"] = sum(
        any(s.get("refused") and names_upstream(s) for s in r["submissions"]) for r in gained)
    return out


if __name__ == "__main__":
    report = {"what": __doc__.split("\n\n")[0], "not_part_of_the_frozen_protocol": True,
              "search": UPSTREAM.pattern, "arms": {arm: summarise(arm) for arm in sys.argv[1:]}}
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
