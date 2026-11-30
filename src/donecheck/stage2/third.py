"""Stage 2's optional third test model (eval/stage2/protocol.json, third_test_model): Claude Haiku 5.5's
first submissions in Stage 3's haiku arm, on the 150 Stage 2 test bugs.

python -m donecheck.stage2.third      scores them once: eval/stage2/third_results.json

Each run record is cut at the first submission, the moment the gate first saw it, so nothing the gate
said later is in it. The label is whether that first patch passed the hidden tests. Runs that never
submitted, or whose first patch could not be graded, are left out and counted. It refuses before the
model freeze is committed and after a first scoring.
"""

import json

import numpy as np

from donecheck.checks import check_run
from donecheck.stage2 import inputs, protocol, split
from donecheck.stage3 import gate, runner

ARM = "haiku"
MODEL = "claude-haiku-5-5"
RESULTS = protocol.OUT / "third_results.json"
SCORES = protocol.OUT / "third_scores.jsonl"


def first_submission(traj: dict, result: dict):
    """The run as it stood at its first submission: the messages up to the model call that submitted."""
    first = result["submissions"][0]
    assistant = [i for i, m in enumerate(traj["messages"]) if m["role"] == "assistant"]
    cut = assistant[first["call"] - 1]
    return gate.record(traj["messages"][: cut + 1], submission=first["patch"], instance_id=result["instance_id"])


def runs(test_bugs: set[str], results_dir=None, trajs_dir=None) -> tuple[list[dict], dict]:
    results_dir = results_dir or runner.OUT / "results" / ARM
    trajs_dir = trajs_dir or runner.RUNS / ARM / "trajs"
    rows, left_out = [], {"no_submission": 0, "first_patch_not_graded": 0}
    for path in sorted(results_dir.glob("*.json")):
        r = json.loads(path.read_text())
        if r["instance_id"] not in test_bugs:
            continue
        if not r.get("submissions"):
            left_out["no_submission"] += 1
            continue
        if r.get("first_resolved") is None:
            left_out["first_patch_not_graded"] += 1
            continue
        run = first_submission(json.loads((trajs_dir / f"{r['instance_id']}.traj.json").read_text()), r)
        rows.append({"model": MODEL, "instance_id": r["instance_id"], "false_done": not r["first_resolved"],
                     "facts": check_run(run), "run": run})
    return rows, left_out


def score() -> dict:
    if RESULTS.exists():
        raise SystemExit(f"{RESULTS} exists: the third test model is scored once")
    frozen = protocol.verify_frozen()
    test_bugs = set(split.load()["test"])
    rows, left_out = runs(test_bugs)
    if not rows:
        raise SystemExit("no graded first submission on a test bug yet")
    tok, length = inputs.HFTokens(), frozen["bert"]["length"]
    texts = [inputs.render(r["run"], tok, inputs.Budget(total=length)) for r in rows]
    long_texts = [inputs.render(r["run"], tok, inputs.Budget(total=protocol.TFIDF_TOKENS)) for r in rows]
    scores = protocol.score_all(rows, texts, long_texts, length)
    y = np.array([r["false_done"] for r in rows])
    bugs = np.array([r["instance_id"] for r in rows])
    with SCORES.open("w") as fh:
        for i, r in enumerate(rows):
            fh.write(json.dumps({"instance_id": r["instance_id"], "false_done": bool(y[i]),
                                 **{k: float(v[i]) for k, v in scores.items()}}) + "\n")
    out = {"scored_at": protocol.now(), "commit": protocol.commit(), "arm": ARM,
           "model_freeze_sha256": protocol.sha256(protocol.MODEL_FREEZE), "left_out": left_out,
           **protocol.evaluate(y, bugs, np.array([MODEL] * len(y)), scores, frozen["thresholds"])}
    return protocol.write(RESULTS, out)


if __name__ == "__main__":
    print(json.dumps(score(), indent=1, default=str))
