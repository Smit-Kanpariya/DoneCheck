"""Stage 3 results for one arm (FINISH_PLAN.md section 7, Results; the definitions are in the freeze).

python -m donecheck.stage3.analysis ARM     writes eval/stage3/results_<ARM>.json

Main result: the share of bugs fixed by the final patch minus the share fixed by the first patch, with a
95% interval from a paired bootstrap by bug. Bugs whose grading failed twice are left out and counted;
bugs not run are reported as N of 500, never as failures.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from donecheck.scoring import auroc, bootstrap, operating_point
from donecheck.stage3 import runner

BUGS = 500


def load(arm: str, results: Path | None = None) -> list[dict]:
    folder = results or runner.OUT / "results" / arm
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def ledger_after_first_submission(arm: str, rows: list[dict], ledger: Path) -> dict[str, float]:
    """Dollars each bug's agent spent on calls after its first submission (0 when the gate never fired).
    The judge-gated arm's judge calls are counted apart, in judge_summary."""
    first_call = {r["instance_id"]: r["submissions"][0]["call"] for r in rows if r.get("submissions")}
    extra: dict[str, float] = defaultdict(float)
    if ledger.exists():
        for line in ledger.open():
            e = json.loads(line)
            if e.get("role") == "judge":
                continue
            if e["arm"] == arm and e["instance_id"] in first_call and e["call"] > first_call[e["instance_id"]]:
                extra[e["instance_id"]] += e["cost_usd"]
    return extra


def graded(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r.get("first_resolved") is not None and r.get("final_resolved") is not None]


def judge_summary(rows: list[dict], known: list[dict]) -> dict | None:
    """In the judge-gated arm: the Opus judge's calls and dollars, and DoneCheck's verdicts (recorded,
    not used) on the same first submissions as the judge's."""
    if not any("judge_cost" in r for r in rows):
        return None
    verdicts = [s["judge"] for r in rows for s in r.get("submissions", []) if "judge" in s]
    scored = [r for r in known if r.get("submissions") and "donecheck" in r["submissions"][0]]
    y = np.array([not r["first_resolved"] for r in scored])
    s = np.array([r["submissions"][0]["donecheck"]["score"] for r in scored])
    flags = np.array([r["submissions"][0]["donecheck"]["flag"] for r in scored], float)
    return {"judge": {"cost_usd": float(sum(r.get("judge_cost") or 0 for r in rows)),
                      "answered": sum(v["error"] is None for v in verdicts),
                      "no_number": sum(v["error"] is None and v["p"] is None for v in verdicts),
                      "failed_and_recorded": sum(v["error"] is not None for v in verdicts)},
            "donecheck_on_first_submissions": {
                "runs": len(scored), "false_done": int(y.sum()),
                "auroc": auroc(y, s) if 0 < y.sum() < len(y) else None,
                "at_gate_threshold": operating_point(y, flags, 0.5) if len(scored) else None}}


def compare(arm: str, base: str = "haiku", results: Path | None = None) -> dict:
    """This arm against `base` on the bugs graded in both: the final-patch fix shares (the comparison) and
    the first-patch shares (the same agent up to its first submission, so a check of run-to-run noise),
    each difference with a 95% interval from a paired bootstrap by bug."""
    root = results or runner.OUT / "results"
    a = {r["instance_id"]: r for r in graded(load(arm, root / arm))}
    b = {r["instance_id"]: r for r in graded(load(base, root / base))}
    both = np.array(sorted(set(a) & set(b)))
    out = {"arms": [arm, base], "bugs_graded_in_both": len(both)}
    if not len(both):
        return out
    for which in ("final", "first"):
        x = np.array([bool(a[i][f"{which}_resolved"]) for i in both], float)
        z = np.array([bool(b[i][f"{which}_resolved"]) for i in both], float)
        lo, hi = bootstrap(both, lambda p, q: p.mean() - q.mean(), x, z)
        out[which] = {f"{arm}_share": float(x.mean()), f"{base}_share": float(z.mean()),
                      "difference": float(x.mean() - z.mean()), "difference_95": [lo, hi]}
    return out


def analyse(arm: str, results: Path | None = None, ledger: Path | None = None) -> dict:
    rows = load(arm, results)
    if not rows:
        raise SystemExit(f"no results for the {arm} arm")
    known = graded(rows)
    first = np.array([bool(r["first_resolved"]) for r in known])
    final = np.array([bool(r["final_resolved"]) for r in known])
    bugs = np.array([r["instance_id"] for r in known])
    lo, hi = bootstrap(bugs, lambda a, b: a.mean() - b.mean(), final.astype(float), first.astype(float))
    fired = np.array([r["gate_fired"] > 0 for r in known])
    extra = ledger_after_first_submission(arm, known, ledger or claude_ledger())
    scored = [r for r in known if r.get("submissions")]  # a run the model ended by refusing has no submission
    calls_after = np.array([r["api_calls"] - r["submissions"][0]["call"] for r in scored], int)
    fired_scored = np.array([r["gate_fired"] > 0 for r in scored], bool)
    y = np.array([not r["first_resolved"] for r in scored])  # a false "done" at the first submission
    s = np.array([r["submissions"][0]["score"] for r in scored])
    by_repo = defaultdict(lambda: [0, 0, 0])
    for r in known:
        by_repo[r["repo"]][0] += 1
        by_repo[r["repo"]][1] += bool(r["first_resolved"])
        by_repo[r["repo"]][2] += bool(r["final_resolved"])
    gold_ok = np.array([r.get("gold_resolved") is True for r in known])
    if gold_ok.any():
        glo, ghi = bootstrap(bugs[gold_ok], lambda a, b: a.mean() - b.mean(), final[gold_ok].astype(float),
                             first[gold_ok].astype(float))
        on_gold = {"bugs": int(gold_ok.sum()), "first_share": float(first[gold_ok].mean()),
                   "final_share": float(final[gold_ok].mean()),
                   "difference": float(final[gold_ok].mean() - first[gold_ok].mean()), "difference_95": [glo, ghi]}
    else:
        on_gold = None
    out = {
        "arm": arm, "bugs_run": len(rows), "of": BUGS, "graded": len(known),
        "gold_patch_fails_here": [r["instance_id"] for r in known if r.get("gold_resolved") is False],
        "on_bugs_whose_gold_patch_passes_here": on_gold,
        "grading_failed": [r["instance_id"] for r in rows if r not in known],
        "crashed": sum(bool(r.get("crashed")) for r in rows),
        "exit_status": {k: sum(r.get("exit_status") == k for r in rows) for k in sorted({r.get("exit_status") for r in rows})},
        "first_fixed": int(first.sum()), "final_fixed": int(final.sum()),
        "first_share": float(first.mean()), "final_share": float(final.mean()),
        "main": {"difference": float(final.mean() - first.mean()), "difference_95": [lo, hi],
                 "gate_helped": bool(lo > 0)},
        "fixes_gained": int((~first & final).sum()), "fixes_lost": int((first & ~final).sum()),
        "gate": {"fired_runs": int(fired.sum()), "refusals": int(sum(r["gate_fired"] for r in known)),
                 "fired_and_first_patch_failed": int((fired & ~first).sum()),
                 "fired_and_first_patch_passed": int((fired & first).sum()),
                 "quiet_and_first_patch_failed": int((~fired & ~first).sum())},
        "cost_usd": float(sum(r["cost"] for r in rows)),
        "cost_after_first_submission_usd": float(sum(extra.values())),
        "model_calls_after_first_submission": {"total": int(calls_after.sum()),
                                               "mean_when_fired": float(calls_after[fired_scored].mean())
                                               if fired_scored.any() else 0.0},
        "by_repo": {k: {"bugs": v[0], "first_fixed": v[1], "final_fixed": v[2]} for k, v in sorted(by_repo.items())},
        "checker_on_first_submissions": {
            "runs": len(scored), "false_done": int(y.sum()),
            "auroc": auroc(y, s) if 0 < y.sum() < len(y) else None,
            "at_gate_threshold": operating_point(y, np.array([r["submissions"][0]["flag"] for r in scored], float), 0.5)},
    }
    return out | (judge_summary(rows, known) or {})


def claude_ledger() -> Path:
    from donecheck.stage3 import claude_model
    return claude_model.LEDGER


if __name__ == "__main__":
    from donecheck.stage3 import judge_gate
    arm = sys.argv[1]
    result = analyse(arm)
    if arm == judge_gate.ARM_NAME:
        result["against_the_haiku_arm"] = compare(arm, "haiku")
    (runner.OUT / f"results_{arm}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
