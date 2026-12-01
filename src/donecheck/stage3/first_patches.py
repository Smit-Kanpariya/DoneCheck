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
fails whatever the code does, and any rule that turns back such patches would catch it. In the
judge-gated arm the gate's score is the judge's, and DoneCheck's recorded score is reported beside it.

Last, for two arms whose agent is the same up to its first submission, where their first-patch shares
part (`first_patch_gap`).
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
    out["gate_scorer"] = "Opus 5.5 judge" if rows and "judge" in rows[0]["submissions"][0] else "DoneCheck fold checker"
    if applied and all("donecheck" in r["submissions"][0] for r in applied):  # the judge arm records DoneCheck too
        d = np.array([r["submissions"][0]["donecheck"]["score"] for r in applied])
        d_flags = np.array([r["submissions"][0]["donecheck"]["flag"] for r in applied], float)
        out["donecheck_recorded_on_first_patches_that_applied"] = {
            "auroc": auroc(y, d) if 0 < y.sum() < len(y) else None,
            "at_gate_threshold": operating_point(y, d_flags, 0.5)}
    return out


def first_patch_gap(arm: str, other: str, results_a: Path | None = None, results_b: Path | None = None) -> dict:
    """Two arms whose agent is the same up to its first submission: where their first-patch shares part.
    A bug differs either because one run never submitted (it ended on a model refusal) or because both
    submitted and only one first patch passed."""
    mine = {r["instance_id"]: r for r in analysis.graded(analysis.load(arm, results_a))}
    theirs = {r["instance_id"]: r for r in analysis.graded(analysis.load(other, results_b))}
    both = sorted(set(mine) & set(theirs))
    sub = {i: (bool(mine[i].get("submissions")), bool(theirs[i].get("submissions"))) for i in both}
    fixed = {i: (bool(mine[i]["first_resolved"]), bool(theirs[i]["first_resolved"])) for i in both}
    only = {arm: [i for i in both if fixed[i][0] and not fixed[i][1]],
            other: [i for i in both if fixed[i][1] and not fixed[i][0]]}
    shared = [i for i in both if all(sub[i])]
    x = np.array([fixed[i][0] for i in shared], float)
    z = np.array([fixed[i][1] for i in shared], float)
    lo, hi = bootstrap(np.array(shared), lambda p, q: p.mean() - q.mean(), x, z) if shared else (None, None)
    return {"arms": [arm, other], "bugs_graded_in_both": len(both),
            "no_first_submission": {arm: sum(not s[0] for s in sub.values()), other: sum(not s[1] for s in sub.values())},
            "first_patch_fixed_in_one_arm_only": {k: len(v) for k, v in only.items()},
            "of_those_the_other_arm_never_submitted": {arm: sum(not sub[i][1] for i in only[arm]),
                                                       other: sum(not sub[i][0] for i in only[other])},
            "where_both_submitted": {"bugs": len(shared), f"{arm}_share": float(x.mean()) if shared else None,
                                     f"{other}_share": float(z.mean()) if shared else None,
                                     "difference": float(x.mean() - z.mean()) if shared else None,
                                     "difference_95": [lo, hi]}}


SAME_AGENT = (("haiku-judge", "haiku"),)  # the same agent up to the first submission (freeze_haiku_judge.json)


if __name__ == "__main__":
    arms = sys.argv[1:]
    report = {"what": __doc__.split("\n\n")[0], "not_part_of_the_frozen_protocol": True,
              "arms": {arm: summarise(arm) for arm in arms},
              "first_patch_gaps": [first_patch_gap(a, b) for a, b in SAME_AGENT if a in arms and b in arms]}
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
