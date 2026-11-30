"""The Stage 3 gate: an agent that cannot stop at a weak "done" (FINISH_PLAN.md section 7).

At each submission the run so far goes through Stage 1's loader and checks, and the bug's fold checker
scores it. At or above the checker's threshold the submission is refused with a fixed message listing up
to three plain reasons, at most twice per run; the third submission is always accepted. The gate reads
only the run record, never the hidden tests or the correct fix.

No bug is gated by a checker trained on it: the 500 bugs split into 5 folds, seeded and balanced by
repository, and each fold's checker is Stage 1's recipe (25 facts, logistic regression) refit on the six
Stage 1 models' runs of the other 400 bugs. Its threshold is the lowest score that flags at most 15% of
fixed runs in leave-one-model-out cross-validation on those training runs.
"""

import json
from pathlib import Path

import numpy as np
from minisweagent.agents.default import DefaultAgent, NonTerminatingException, Submitted, TerminatingException

from donecheck import model as dc_model
from donecheck.checks import check_run
from donecheck.cli import explain
from donecheck.loader import (NEWER_SUBMIT_WORD, OLDER_SUBMIT_WORD, TASK_END, TASK_START, Run, instruction_wording,
                              parse_steps)
from donecheck.scoring import threshold_at
from donecheck.stage2.split import repo

REFUSALS = 2
FALSE_ALARM = 0.15
FOLDS = 5
SEED = 20261129
CHECKERS = Path("eval/stage3/checkers")
SUBMIT_WORDS = (NEWER_SUBMIT_WORD, OLDER_SUBMIT_WORD)
AGENT_VERSION = "1.17.2"

REFUSAL = """Your submission was not accepted yet. An automatic review of your work so far found too little \
evidence that the fix works:
{reasons}
Check your work: reproduce the problem, then run the relevant existing tests or your own script after your \
last edit, and fix anything that fails. Then submit again with the same command. The review can turn a \
submission back at most {limit} times; this was time {number}."""


class Refused(NonTerminatingException):
    def __init__(self, text: str, number: int, raw: str, returncode: int):
        super().__init__(text)
        self.number, self.raw, self.returncode = number, raw, returncode


class Stopped(TerminatingException):
    """The runner asked every run to stop (heat, power, disk or the stop file); the bug runs again later."""


def record(messages: list[dict], submission: str | None = None, instance_id: str = "") -> Run:
    """The run so far as Stage 1's loader sees a finished run. A refused submission's reply becomes the
    submit command's own output, which is what ran; with `submission`, the run ends by submitting it."""
    msgs = []
    for m in messages:
        extra = m.get("extra") or {}
        if m["role"] == "user" and "refusal" in extra:
            content = f"<returncode>{extra['returncode']}</returncode>\n<output>\n{extra['submit_output']}</output>"
        else:
            content = m["content"]
        msgs.append({"role": m["role"], "content": content})
    exit_status = "Submitted" if submission is not None else "LimitsExceeded"
    if submission is not None:
        msgs.append({"role": "user", "content": submission})
    path = Path(f"<stage3 run {instance_id}>")
    task = msgs[1]["content"]
    return Run(instance_id=instance_id, model="", agent_version=AGENT_VERSION, exit_status=exit_status,
               submitted=submission is not None, submission=submission or "",
               wording=instruction_wording(task, path), resolved=None,
               steps=parse_steps(msgs, exit_status, submission or "", path),
               task=task.split(TASK_END, 1)[0].split(TASK_START, 1)[-1].strip())


class GatedAgent(DefaultAgent):
    def __init__(self, model, env, *, checker: dict, instance_id: str = "", stop=None, **kwargs):
        super().__init__(model, env, **kwargs)
        self.checker, self.instance_id = checker, instance_id
        self.stop = stop or (lambda: False)
        self.submissions: list[dict] = []

    def step(self) -> dict:
        if self.stop():
            raise Stopped("stopped by the runner")
        try:
            return super().step()
        except Refused as r:
            self.add_message("user", str(r), extra={"refusal": r.number, "submit_output": r.raw,
                                                    "returncode": r.returncode})
            return {}

    def has_finished(self, output: dict):
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if not (lines and lines[0].strip() in SUBMIT_WORDS):
            return
        patch = "".join(lines[1:])
        verdict = explain(self.checker, check_run(record(self.messages, patch, self.instance_id)), top=3)
        refusals = sum(s["refused"] for s in self.submissions)
        refuse = bool(verdict["flag"]) and refusals < REFUSALS
        self.submissions.append({"call": self.model.n_calls, "score": verdict["score"], "flag": bool(verdict["flag"]),
                                 "refused": refuse, "reasons": verdict["towards_flag"], "patch": patch})
        if refuse:
            reasons = "\n".join(f"- {r}" for r in verdict["towards_flag"][:3]) or "- no specific reason"
            raise Refused(REFUSAL.format(reasons=reasons, limit=REFUSALS, number=refusals + 1),
                          refusals + 1, output.get("output", ""), int(output.get("returncode", 0)))
        raise Submitted(patch)


def bug_folds(ids: list[str], seed: int = SEED, k: int = FOLDS) -> dict[str, int]:
    """Each repository's bugs, in a seeded random order, dealt round the k folds in turn."""
    rng = np.random.default_rng(seed)
    fold_of, offset = {}, 0
    for r in sorted({repo(i) for i in ids}):
        members = sorted(i for i in ids if repo(i) == r)
        for j, idx in enumerate(rng.permutation(len(members))):
            fold_of[members[idx]] = (offset + j) % k
        offset += len(members)
    return fold_of


def build_checkers(rows: list[dict], out: Path = CHECKERS) -> dict:
    """Fit and write the five fold checkers from Stage 1 rows (evaluate.table) of the six Stage 1 models."""
    y = np.array([r["false_done"] for r in rows])
    bugs = np.array([r["instance_id"] for r in rows])
    models = np.array([r["model"] for r in rows])
    names, X = dc_model.matrix([r["facts"] for r in rows])
    fold_of = bug_folds(sorted(set(bugs)))
    out.mkdir(parents=True, exist_ok=True)
    summary = {"seed": SEED, "folds": FOLDS, "false_alarm_target": FALSE_ALARM, "models": sorted(set(models)),
               "fold_sizes": {str(f): sum(v == f for v in fold_of.values()) for f in range(FOLDS)}, "checkers": []}
    for f in range(FOLDS):
        train = np.array([fold_of[b] != f for b in bugs])
        fitted = dc_model.fit(X[train], y[train])
        cv_scores, _ = dc_model.leave_one_model_out(X[train], y[train], models[train])
        threshold = threshold_at(y[train], cv_scores, FALSE_ALARM)
        artifact = dc_model.export(fitted, names, threshold, {
            "fold": f, "train_runs": int(train.sum()), "train_bugs": len(set(bugs[train])),
            "threshold_rule": "lowest leave-one-model-out score on the training runs that flags at most 15% "
                              "of their fixed runs"})
        (out / f"fold{f}.json").write_text(json.dumps(artifact, indent=1) + "\n")
        summary["checkers"].append({"fold": f, "train_runs": int(train.sum()), "threshold": threshold,
                                    "cv_false_alarm": float((cv_scores[~y[train]] >= threshold).mean()),
                                    "cv_catch": float((cv_scores[y[train]] >= threshold).mean())})
    (out / "folds.json").write_text(json.dumps(fold_of, indent=0, sort_keys=True) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def load_checkers(folder: Path = CHECKERS) -> tuple[dict[str, int], list[dict]]:
    fold_of = json.loads((folder / "folds.json").read_text())
    return fold_of, [json.loads((folder / f"fold{f}.json").read_text()) for f in range(FOLDS)]


def main() -> None:
    from donecheck import evaluate
    rows = evaluate.table("data")[0] + evaluate.table("data_final")[0]
    summary = build_checkers(rows)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
