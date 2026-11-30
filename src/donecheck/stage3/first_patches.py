"""Where the gate's added fixes came from: each run's first submitted patch, by kind. Exploratory.

Written after the Haiku and Sonnet results were in, so nothing here is part of the frozen protocol.

python -m donecheck.stage3.first_patches ARM...     writes eval/stage3/first_patches.json

A first patch is one of four kinds, from the run's grading record:
- empty: the agent submitted no change at all;
- not applied: a change the SWE-bench harness could not apply to the code;
- applied, failed: it applied, and the hidden tests failed;
- applied, passed.

For each kind: the runs, how many the gate turned back, and the fixes gained and lost. Then the main
result and the checker's AUROC again, on the runs whose first patch applied: an empty or broken patch
fails whatever the code does, and any rule that turns back such patches would catch it.
"""

import json
import sys
from pathlib import Path

import numpy as np

from donecheck.scoring import auroc, bootstrap, operating_point
from donecheck.stage3 import analysis, runner

KINDS = ("empty", "not applied", "applied, failed", "applied, passed")
OUT = runner.OUT / "first_patches.json"


def kind(row: dict) -> str:
    if not row["submissions"][0]["patch"].strip():
        return "empty"
    if row["grades"]["first"].get("applied") is False:
        return "not applied"
    return "applied, passed" if row["first_resolved"] else "applied, failed"


def first_reply_in_tool_markup(arm: str, ids: list[str], trajs: Path) -> int | None:
    """How many of these runs' first replies were written as made-up tool calls ("<invoke ...>")
    instead of one shell command. Reads the run files, which stay local; None when they are absent."""
    found = 0
    for iid in ids:
        path = trajs / f"{iid}.traj.json"
        if not path.exists():
            return None
        first = next(m for m in json.loads(path.read_text())["messages"] if m["role"] == "assistant")
        text = first["content"] if isinstance(first["content"], str) else json.dumps(first["content"])
        found += "<invoke" in text
    return found


def summarise(arm: str, results: Path | None = None, trajs: Path | None = None) -> dict:
    rows = [r for r in analysis.graded(analysis.load(arm, results)) if r.get("submissions")]
    out: dict = {"arm": arm, "first_submissions": len(rows), "kinds": {}}
    for k in KINDS:
        mine = [r for r in rows if kind(r) == k]
        out["kinds"][k] = {"runs": len(mine), "turned_back": sum(r["gate_fired"] > 0 for r in mine),
                           "fixes_gained": sum(not r["first_resolved"] and bool(r["final_resolved"]) for r in mine),
                           "fixes_lost": sum(bool(r["first_resolved"]) and not r["final_resolved"] for r in mine)}
    at_call_1 = [r["instance_id"] for r in rows if kind(r) == "empty" and r["submissions"][0]["call"] == 1]
    out["empty_at_the_first_call"] = len(at_call_1)
    out["of_those_first_reply_in_tool_markup"] = first_reply_in_tool_markup(
        arm, at_call_1, trajs or runner.RUNS / arm / "trajs")
    applied = [r for r in rows if kind(r).startswith("applied")]
    bugs = np.array([r["instance_id"] for r in applied])
    first = np.array([bool(r["first_resolved"]) for r in applied], float)
    final = np.array([bool(r["final_resolved"]) for r in applied], float)
    lo, hi = bootstrap(bugs, lambda a, b: a.mean() - b.mean(), final, first) if len(applied) else (None, None)
    out["on_runs_whose_first_patch_applied"] = {
        "runs": len(applied), "first_share": float(first.mean()) if len(applied) else None,
        "final_share": float(final.mean()) if len(applied) else None,
        "difference": float(final.mean() - first.mean()) if len(applied) else None, "difference_95": [lo, hi]}
    y = np.array([not r["first_resolved"] for r in applied], bool)  # a false "done" at the first submission
    s = np.array([r["submissions"][0]["score"] for r in applied])
    flags = np.array([r["submissions"][0]["flag"] for r in applied], float)
    out["checker_on_first_patches_that_applied"] = {
        "runs": len(applied), "false_done": int(y.sum()),
        "auroc": auroc(y, s) if 0 < y.sum() < len(y) else None,
        "at_gate_threshold": operating_point(y, flags, 0.5) if len(applied) else None}
    return out


if __name__ == "__main__":
    report = {"what": __doc__.split("\n\n")[0], "not_part_of_the_frozen_protocol": True,
              "arms": {arm: summarise(arm) for arm in sys.argv[1:]}}
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
