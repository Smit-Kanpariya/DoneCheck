"""The Stage 3 freeze (FINISH_PLAN.md section 7): everything the main arms run with, written after the
gold check and the pilot and before the first Verified bug, for Smit to review.

python -m donecheck.stage3.freeze      writes eval/stage3/freeze.json

The runner refuses the haiku and sonnet arms until the file is committed unchanged and every setting in
it still matches the code, so nothing can change between the review and the run.
"""

import dataclasses
import hashlib
import json
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from donecheck.stage3 import claude_model, gate, grading, runner

FREEZE = runner.OUT / "freeze.json"
STAGE2_PROTOCOL = Path("eval/stage2/protocol.json")
MAIN_RESULT = ("the share of the 500 bugs fixed by the final patch minus the share fixed by the first patch, "
               "with a 95% interval from a paired bootstrap by bug (2,000 resamples, seed 20261117); the gate "
               "helped if the interval is above 0")
# Gold-check bugs whose official fix fails here for a reason outside the harness. Smit reviews this list
# with the freeze; any other failure blocks it.
GOLD_EXCEPTIONS = {
    "psf__requests-863": "a 2012 bug whose tests call the live httpbin.org service: its 4 FAIL_TO_PASS tests "
                         "passed with the gold patch, and 4 PASS_TO_PASS tests failed on that service's replies "
                         "(HTTP 429 and headers it no longer sends), with and without the fix",
}
ALSO_REPORTED = ["how often the gate fired, and how often a fired gate was right (the first patch failed)",
                 "fixes gained and fixes lost between the first and the final patch",
                 "extra steps and dollars per run",
                 "results by repository",
                 "DoneCheck's AUROC on Haiku 5.5's first submissions (a new model, on bugs its checker never "
                 "trained on)",
                 "bugs not run (cut short by the deadline, a cap or a stop) as N of 500, never as failures",
                 "the main result again on the bugs whose official fix passes on this Mac (graded after each run)"]
SONNET_LINE = ("The Sonnet 5.5 arm runs under this same freeze, on the same bug order, with one change: model "
               "claude-sonnet-5-5 at medium effort, run cap $1.50, arm cap $75, and no new start after "
               "Wednesday 2 December 12:00.")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def settings() -> dict:
    """Every setting the main arms depend on, read from the code as it is now."""
    from minisweagent.config import builtin_config_dir
    config = builtin_config_dir / "extra" / "swebench.yaml"
    agent, env = runner.agent_config(0.0)
    model = {k: v for k, v in dataclasses.asdict(claude_model.ClaudeModelConfig()).items()
             if k not in ("arm", "instance_id", "ledger", "model_name", "effort", "reservation", "reserved_usd")}
    return {
        "versions": {p: version(p) for p in ("mini-swe-agent", "swebench", "anthropic")},
        "agent": {"config_file_sha256": sha256(config), "step_limit": agent["step_limit"],
                  "environment": env, "cost_limit": "the arm's run cap"},
        "model": model | {"thinking": "adaptive", "prompt_caching": "automatic", "sampling_parameters": "none sent",
                          "prices_per_million_tokens": claude_model.PRICES},
        "arms": runner.ARMS,
        "gate": {"refusals": gate.REFUSALS, "false_alarm": gate.FALSE_ALARM, "folds": gate.FOLDS,
                 "fold_seed": gate.SEED, "message": gate.REFUSAL,
                 "checkers_sha256": {p.name: sha256(p) for p in sorted(gate.CHECKERS.glob("*.json"))}},
        "bugs": {"set": "SWE-bench Verified, all 500", "order_seed": runner.ORDER_SEED},
        "grading": {"timeout_s": grading.TIMEOUT_S, "attempts": runner.GRADE_ATTEMPTS,
                    "run_attempts": runner.RUN_ATTEMPTS, "patches": "the first and the final submission, graded "
                                                                     "once when they are the same"},
        "pacing": {"start_workers": 4, "top_workers": 6, "raise_after_s": 3600,
                   "min_free_memory_pct": runner.MIN_FREE_MEMORY_PCT},
    }


def pilot_summary() -> dict:
    rows = [json.loads(p.read_text()) for p in sorted((runner.OUT / "results" / "pilot").glob("*.json"))]
    if not rows:
        raise SystemExit("run the pilot first")
    n = len(rows)
    return {"bugs": n, "cost_usd": round(sum(r["cost"] for r in rows), 4),
            "mean_cost_usd": round(sum(r["cost"] for r in rows) / n, 4),
            "mean_run_minutes": round(sum(r.get("run_seconds") or 0 for r in rows) / n / 60, 1),
            "gate_fired": sum(bool(r.get("gate_fired")) for r in rows),
            "first_resolved": sum(r.get("first_resolved") is True for r in rows),
            "final_resolved": sum(r.get("final_resolved") is True for r in rows),
            "crashed": sum(bool(r.get("crashed")) for r in rows)}


def main_arm_started(out: Path = runner.OUT) -> bool:
    """True once the haiku or sonnet arm has written a result file."""
    return any(True for arm in ("haiku", "sonnet") for _ in (out / "results" / arm).glob("*.json"))


def freeze() -> dict:
    if main_arm_started():
        raise SystemExit("a main arm has results, so the freeze can no longer come first")
    gold = json.loads((runner.OUT / "gold_check.json").read_text()) if (runner.OUT / "gold_check.json").exists() else {}
    bugs = gold.get("bugs", [])
    unexplained = [b["instance_id"] for b in bugs if b["gold_resolved"] is not True and b["instance_id"] not in GOLD_EXCEPTIONS]
    if len(bugs) != 12 or unexplained or any(b["unpatched_resolved"] is not False for b in bugs):
        raise SystemExit(f"the gold check has not passed: {unexplained or 'incomplete, or unpatched code passed'}")
    if not STAGE2_PROTOCOL.exists():
        raise SystemExit("Stage 2's protocol must name the third test model before any main-arm run")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    verified, _ = runner.datasets()
    order = runner.seeded_order([x["instance_id"] for x in verified])
    out = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "commit": commit, "settings": settings(),
           "first_bugs_in_order": order[:10], "gold_check_sha256": sha256(runner.OUT / "gold_check.json"),
           "gold_check": {"bugs": len(bugs), "gold_passed": sum(b["gold_resolved"] is True for b in bugs),
                          "unpatched_failed": sum(b["unpatched_resolved"] is False for b in bugs),
                          "exceptions": {i: GOLD_EXCEPTIONS[i] for i in GOLD_EXCEPTIONS
                                         if any(b["instance_id"] == i for b in bugs)}},
           "pilot": pilot_summary(), "stage2_protocol_sha256": sha256(STAGE2_PROTOCOL),
           "main_result": MAIN_RESULT, "also_reported": ALSO_REPORTED, "sonnet_arm": SONNET_LINE}
    FREEZE.write_text(json.dumps(out, indent=1) + "\n")
    return out


def check_frozen() -> None:
    """Refuse a main arm unless the freeze is committed unchanged and still matches the code."""
    if not FREEZE.exists():
        raise SystemExit(f"{FREEZE} is missing: freeze and review first")
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(FREEZE)], capture_output=True).returncode == 0
    if not tracked or subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(FREEZE)]).returncode != 0:
        raise SystemExit(f"commit {FREEZE} unchanged before a main arm runs")
    frozen = json.loads(FREEZE.read_text())["settings"]
    now = json.loads(json.dumps(settings()))
    changed = sorted(k for k in now if now[k] != frozen.get(k))
    if changed:
        raise SystemExit(f"settings changed since the freeze: {changed}")


if __name__ == "__main__":
    print(json.dumps(freeze(), indent=1))
    sys.exit(0)
