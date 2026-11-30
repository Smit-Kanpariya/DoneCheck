"""Do Sonnet 5.5's refusals repeat? A side check, outside the frozen Stage 3 protocol.

In the Sonnet arm, 76 of 497 first calls ended with stop_reason "refusal", before the model had run a single
command. This resends that same first call (the saved system prompt and task message, the same model and
effort) twice for 8 of those bugs, and once for 10 bugs whose first call was answered and whose run went on
to submit. If a refusal belongs to the bug, the first group refuses again and the second does not; if it is
chance, both refuse at about the arm's rate (15%).

One change from the arm: max_tokens is 16,000 instead of 64,000, so a single call cannot cost more than
about $0.17 and the whole check stays under $1. In the arm, 7 of the 76 refusals came after more than
16,000 output tokens; a call cut off there ends as "max_tokens" and is counted apart.

python -m donecheck.stage3.refusal_check     writes eval/stage3/refusal_check.json
"""

import json
import random
import time
from itertools import zip_longest
from pathlib import Path

from donecheck.stage3 import claude_model, runner

MODEL, EFFORT, MAX_TOKENS, ARM_MAX_TOKENS = "claude-sonnet-5-5", "medium", 16_000, 64_000
CAP_USD = 1.00
REFUSED_BUGS, ANSWERED_BUGS, REPEATS, SEED = 8, 10, 2, 20261130
OUT = runner.OUT / "refusal_check.json"
LEDGER = runner.RUNS / "refusal_check" / "ledger.jsonl"


def worst_call(messages: list[dict]) -> float:
    """The most one call can cost: the prompt (at most one token per 3 characters) written to the cache at
    $2.50 per million tokens, plus max_tokens of output at $10."""
    return len(json.dumps(messages)) / 3 * 2.50e-6 + MAX_TOKENS * 10e-6


def first_stops(arm_ledger: Path) -> dict[str, str]:
    """Each bug's first-call stop reason in the Sonnet arm."""
    stops = {}
    for line in arm_ledger.open():
        e = json.loads(line)
        if e.get("arm") == "sonnet" and e.get("call") == 1:
            stops[e["instance_id"]] = e["stop_reason"]
    return stops


def pick(stops: dict[str, str], results: Path) -> tuple[list[str], list[str]]:
    """A seeded sample of first-call refusals, and of bugs whose first call was answered and whose run
    submitted a patch."""
    submitted = set()
    for p in sorted(results.glob("*.json")):
        r = json.loads(p.read_text())
        if r["exit_status"] == "Submitted":
            submitted.add(r["instance_id"])
    rng = random.Random(SEED)
    refused = rng.sample(sorted(i for i, s in stops.items() if s == "refusal"), REFUSED_BUGS)
    answered = rng.sample(sorted(i for i, s in stops.items() if s != "refusal" and i in submitted), ANSWERED_BUGS)
    return refused, answered


def plan(refused: list[str], answered: list[str]) -> list[tuple[str, str, int]]:
    """The first pass sends every bug once, alternating the groups, so a stop at the cap still leaves both;
    later passes repeat only the refused group."""
    first = [c for pair in zip_longest([("refused", i, 1) for i in refused], [("answered", i, 1) for i in answered])
             for c in pair if c]
    return first + [("refused", i, k) for k in range(2, REPEATS + 1) for i in refused]


def summary(rows: list[dict]) -> dict:
    out = {}
    for group in ("refused", "answered"):
        mine = [r for r in rows if r["group"] == group]
        out[group] = {"calls": len(mine), **{s: sum(r["stop_reason"] == s for r in mine)
                                              for s in ("refusal", "end_turn", "max_tokens")},
                      "errors": sum(r["stop_reason"].startswith("error") for r in mine)}
    out["refused_group_by_bug"] = {}
    for r in rows:
        if r["group"] == "refused":
            out["refused_group_by_bug"].setdefault(r["instance_id"], []).append(r["stop_reason"])
    return out


def run(client=None, *, cap: float = CAP_USD, out: Path = OUT, ledger: Path = LEDGER,
        arm_ledger: Path = claude_model.LEDGER, results: Path = runner.OUT / "results" / "sonnet",
        trajs: Path = runner.RUNS / "sonnet" / "trajs") -> dict:
    stops = first_stops(arm_ledger)
    refused, answered = pick(stops, results)
    if client is None:
        import anthropic
        client = anthropic.Anthropic(api_key=claude_model.read_key(), max_retries=8, timeout=900.0)
    report = {"what": __doc__.split("\n\n")[1].replace("\n", " "), "not_part_of_the_frozen_protocol": True,
              "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": MODEL, "effort": EFFORT,
              "max_tokens": MAX_TOKENS, "arm_max_tokens": ARM_MAX_TOKENS, "cap_usd": cap, "seed": SEED,
              "arm_first_calls": {"refusal": sum(s == "refusal" for s in stops.values()), "of": len(stops)},
              "sample": {"refused": refused, "answered": answered}}
    rows, spent, stopped = [], 0.0, None
    for group, iid, repeat in plan(refused, answered):
        messages = json.loads((trajs / f"{iid}.traj.json").read_text())["messages"][:2]
        if spent + worst_call(messages) > cap:
            stopped = f"stopped before call {len(rows) + 1}: ${spent:.4f} spent of the ${cap:.2f} cap"
            break
        model = claude_model.ClaudeModel(client=client, model_name=MODEL, effort=EFFORT, max_tokens=MAX_TOKENS,
                                         arm="refusal-check", instance_id=iid, ledger=str(ledger))
        try:
            stop = model.query(messages)["extra"]["stop_reason"]
        except claude_model.ModelRefused:
            stop = "refusal"
        except Exception as e:  # recorded, not retried beyond the SDK's own retries
            stop = f"error: {type(e).__name__}"
        spent += model.cost
        rows.append({"group": group, "instance_id": iid, "repeat": repeat, "arm_first_stop": stops[iid],
                     "stop_reason": stop, "cost_usd": round(model.cost, 6)})
        report |= {"spent_usd": round(spent, 4), "stopped": stopped, "summary": summary(rows), "calls": rows}
        out.write_text(json.dumps(report, indent=1) + "\n")
    report |= {"finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "spent_usd": round(spent, 4), "stopped": stopped,
               "summary": summary(rows), "calls": rows}
    out.write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ("spent_usd", "stopped", "summary")}, indent=1))
