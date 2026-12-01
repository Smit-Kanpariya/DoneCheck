"""The frontier judge: Claude Opus 5.5 with the frozen judges-v1 prompts (FINISH_PLAN.md section 5).

Same prompts (judges.py), same answer parsing, same threshold rule and same scoring as the local judge
(judging.py); its answers, freeze file and results live apart, under eval/judges/opus/,
eval/judge_freeze_opus.json and eval/results/judges_opus_<split>.json.

- pilot: a few building prompts through the ordinary Messages API, to measure the output tokens the
  model spends (thinking counts), so the batch cost can be estimated before it is sent.
- submit: every unanswered prompt of a split as one Message Batches request (half price). It refuses
  when the estimate passes the budget, and refuses GLM-4.5 until the freeze file exists.
- collect: fetch every finished batch of a split and append the answers in the local judge's format.
  A refusal or a reply without a number is kept and counts as no answer (it scores 50, as before).
- freeze: after the building sample is scored, record the model, request settings and thresholds.

Every request also passes the project's one $200 cap (donecheck.spend). A pilot call reserves its worst
case first; a batch reserves every request at its worst (each prompt byte counted as a token, each answer
at MAX_TOKENS) and, when the whole split does not fit under the cap, sends only the first requests that
do. Collect records the real costs and ends the reservation; submit then sends the rest.

No fallback model is used, so every answer comes from the one model. No sampling parameter is sent.
The API key is read from ~/.config/donecheck/anthropic-key and never printed.
"""

import json
import re
import subprocess
import time
from pathlib import Path

from donecheck import judges, judging, spend

MODEL = "claude-opus-5-5"
EFFORT = "medium"  # the model's default effort
MAX_TOKENS = 16_000  # thinking counts toward it
DIR = judging.JUDGE_DIR / "opus"
FREEZE = Path("eval/judge_freeze_opus.json")
KEY_FILE = Path.home() / ".config/donecheck/anthropic-key"
# Dollars per million tokens for Claude Opus 5.5 (Claude API skill, checked 2026-11-29): input, output.
PRICE = {"messages": (4.00, 20.00), "batch": (2.00, 10.00)}
BUDGET_USD = 45.0  # the whole frontier judge (decision 3)
ASK_ABOVE_USD = {"building": 11.0}  # ask Smit before a building batch estimated above this


def client():
    import anthropic
    if not KEY_FILE.is_file():
        raise SystemExit(f"No API key file at {KEY_FILE} (FINISH_PLAN.md, decision 8)")
    return anthropic.Anthropic(api_key=KEY_FILE.read_text().strip(), max_retries=8)


def params(prompt: str) -> dict:
    return {"model": MODEL, "max_tokens": MAX_TOKENS, "output_config": {"effort": EFFORT},
            "messages": [{"role": "user", "content": prompt}]}


def prompts(split: str) -> list[dict]:
    """Every prompt of the split, both judges, each with a short custom id (judge letter and index)."""
    out = []
    for judge in judges.JUDGES:
        path = judging.JUDGE_DIR / split / f"prompts_{judge}.jsonl"
        for i, line in enumerate(path.open(encoding="utf-8")):
            out.append(json.loads(line) | {"custom_id": f"{judge[0]}{i:04d}"})
    return out


def answers_path(judge: str, split: str) -> Path:
    return DIR / f"answers_{judge}_{split}.jsonl"


def answered(split: str) -> set[tuple[str, str, str]]:
    done = set()
    for judge in judges.JUDGES:
        if answers_path(judge, split).exists():
            done |= {(judge, *k) for k in judges.read_answers(answers_path(judge, split))}
    return done


def spent() -> float:
    total = 0.0
    for path in DIR.glob("answers_*.jsonl"):
        total += sum(a.get("cost_usd") or 0 for a in judges.read_answers(path).values())
    return total


def cost(usage, via: str) -> float:
    rate_in, rate_out = PRICE[via]
    tokens_in = (usage.input_tokens + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
                 + (getattr(usage, "cache_read_input_tokens", 0) or 0))
    return (tokens_in * rate_in + usage.output_tokens * rate_out) / 1e6


def worst_request(prompt: str, via: str) -> float:
    """The most one request can cost: every byte of the prompt as a token (a token is at least one byte),
    plus a little for the message wrapper, and the answer at MAX_TOKENS."""
    rate_in, rate_out = PRICE[via]
    return ((len(prompt.encode("utf-8")) + 100) * rate_in + MAX_TOKENS * rate_out) / 1e6


def batch_files(split: str) -> list[Path]:
    return sorted(DIR.glob(f"batch_{split}_*.json"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))


def answer_row(p: dict, msg, via: str, seconds: float | None) -> dict:
    text = "".join(b.text for b in msg.content if b.type == "text") if msg.stop_reason != "refusal" else ""
    return {"model": p["model"], "instance_id": p["instance_id"], "judge": p["judge"],
            "prompt_version": p["prompt_version"], "judge_model": MODEL, "effort": EFFORT, "via": via,
            "answer": text, "stop_reason": msg.stop_reason, "input_tokens": msg.usage.input_tokens,
            "output_tokens": msg.usage.output_tokens, "cost_usd": cost(msg.usage, via),
            "seconds": None if seconds is None else round(seconds, 2)}


def append(row: dict, split: str) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    with answers_path(row["judge"], split).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def pilot(n_per_judge: int = 5, api=None) -> dict:
    """Answer the first few building prompts of each judge one by one, to measure output tokens."""
    api = api or client()
    done, sent = answered("building"), []
    for judge in judges.JUDGES:
        todo = [p for p in prompts("building") if p["judge"] == judge
                and (judge, p["model"], p["instance_id"]) not in done][:n_per_judge]
        for p in todo:
            with spend.reservation("judge pilot", worst_request(p["prompt"], "messages")) as rid:
                start = time.time()
                msg = api.messages.create(**params(p["prompt"]))
                row = answer_row(p, msg, "messages", time.time() - start)
                spend.record("judge pilot", row["cost_usd"], res=rid, model=MODEL)
            append(row, "building")
            sent.append(row)
    return {"sent": len(sent), "output_tokens": [r["output_tokens"] for r in sent],
            "input_tokens": [r["input_tokens"] for r in sent], "cost_usd": sum(r["cost_usd"] for r in sent)}


def estimate(split: str) -> dict:
    """The batch's likely cost, from the pilot's tokens per character and output tokens per answer."""
    rows = [r for j in judges.JUDGES if answers_path(j, "building").exists()
            for r in judges.read_answers(answers_path(j, "building")).values() if r.get("via") == "messages"]
    if not rows:
        raise SystemExit("run the pilot first: its answers give the token rates")
    by_key = {(p["judge"], p["model"], p["instance_id"]): p for p in prompts("building")}
    chars = sum(len(by_key[(r["judge"], r["model"], r["instance_id"])]["prompt"]) for r in rows)
    tokens_per_char = sum(r["input_tokens"] for r in rows) / chars
    out_per_answer = sum(r["output_tokens"] for r in rows) / len(rows)
    out_max = max(r["output_tokens"] for r in rows)
    done = answered(split)
    todo = [p for p in prompts(split) if (p["judge"], p["model"], p["instance_id"]) not in done]
    tokens_in = tokens_per_char * sum(len(p["prompt"]) for p in todo)
    rate_in, rate_out = PRICE["batch"]
    expected = (tokens_in * rate_in + len(todo) * out_per_answer * rate_out) / 1e6
    high = (tokens_in * rate_in + len(todo) * out_max * rate_out) / 1e6
    return {"split": split, "requests": len(todo), "input_tokens": round(tokens_in),
            "output_tokens_per_answer": out_per_answer, "expected_usd": expected,
            "if_every_answer_were_as_long_as_the_longest_pilot_answer_usd": high,
            "worst_case_reserved_under_the_total_cap_usd": sum(worst_request(p["prompt"], "batch") for p in todo),
            "spent_so_far_usd": spent()}


def submit(split: str, api=None, approved_usd: float | None = None) -> dict:
    if split == "final":
        frozen = json.loads(FREEZE.read_text()) if FREEZE.exists() else {}
        if frozen.get("judge_model") != MODEL:
            raise SystemExit(f"freeze the frontier judge on the building sample first ({FREEZE})")
    for f in batch_files(split):
        if json.loads(f.read_text()).get("collected") is not True:
            raise SystemExit(f"{f} holds a batch that is not collected yet")
    est = estimate(split)
    if est["requests"] == 0:
        return {"split": split, "requests": 0}
    if est["spent_so_far_usd"] + est["expected_usd"] > BUDGET_USD:
        raise SystemExit(f"the estimate {est['expected_usd']:.2f} would pass the ${BUDGET_USD:.0f} judge budget")
    ask = ASK_ABOVE_USD.get(split)
    if ask is not None and est["expected_usd"] > ask and (approved_usd is None or est["expected_usd"] > approved_usd):
        raise SystemExit(f"the {split} batch is estimated at ${est['expected_usd']:.2f}, above ${ask:.0f}: ask first")
    api = api or client()
    done = answered(split)
    todo = [p for p in prompts(split) if (p["judge"], p["model"], p["instance_id"]) not in done]
    left, worst, n = spend.state()["left_usd"], 0.0, 0
    for p in todo:  # the first requests whose worst cases fit under the total cap
        w = worst_request(p["prompt"], "batch")
        if worst + w > left:
            break
        worst, n = worst + w, n + 1
    if n == 0:
        raise SystemExit(f"not one {split} request fits under the ${spend.CAP_USD:.0f} total cap ({spend.state()})")
    try:
        rid = spend.reserve(f"judge {split} batch", worst, process=False)
    except spend.OverBudget as err:
        raise SystemExit(str(err)) from err
    try:
        batch = api.messages.batches.create(requests=[{"custom_id": p["custom_id"], "params": params(p["prompt"])}
                                                      for p in todo[:n]])
    except BaseException:
        spend.release(rid)
        raise
    record = {"batch_id": batch.id, "split": split, "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "requests": n, "left_for_a_later_batch": len(todo) - n, "estimate": est, "model": MODEL,
              "effort": EFFORT, "max_tokens": MAX_TOKENS, "reservation": rid, "reserved_usd": worst,
              "collected": False}
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / f"batch_{split}_{len(batch_files(split)) + 1}.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def collect(split: str, api=None) -> dict:
    pending = [(f, json.loads(f.read_text())) for f in batch_files(split)]
    pending = [(f, r) for f, r in pending if not r.get("collected")]
    if not pending:
        return {"split": split, "already_collected": True}
    api = api or client()
    by_id = {p["custom_id"]: p for p in prompts(split)}
    out = {"split": split, "answers": 0, "not_answered": 0, "still_running": []}
    for batch_file, record in pending:
        batch = api.messages.batches.retrieve(record["batch_id"])
        if batch.processing_status != "ended":
            counts = batch.request_counts
            out["still_running"].append({"batch_id": record["batch_id"], "status": batch.processing_status,
                                         "processing": counts.processing, "succeeded": counts.succeeded,
                                         "errored": counts.errored})
            continue
        kept, failed = 0, []
        for entry in api.messages.batches.results(record["batch_id"]):
            if entry.result.type == "succeeded":
                row = answer_row(by_id[entry.custom_id], entry.result.message, "batch", None)
                append(row, split)
                spend.record(f"judge {split} batch", row["cost_usd"], res=record["reservation"], model=MODEL)
                kept += 1
            else:  # errored, cancelled or expired requests are not billed
                failed.append({"custom_id": entry.custom_id, "type": entry.result.type})
        spend.release(record["reservation"])
        record |= {"collected": True, "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "answers": kept,
                   "not_answered": failed}
        batch_file.write_text(json.dumps(record, indent=1) + "\n")
        out["answers"] += kept
        out["not_answered"] += len(failed)
    done = answered(split)
    out["unanswered"] = sum((p["judge"], p["model"], p["instance_id"]) not in done for p in prompts(split))
    return out | {"spent_usd": spent(), "total": spend.state()}


def freeze() -> dict:
    """Before any GLM-4.5 request: the model, the request settings and the building thresholds."""
    if any(answers_path(j, "final").exists() for j in judges.JUDGES):
        raise SystemExit("GLM-4.5 answers already exist, so the frontier judge can no longer be frozen")
    building = json.loads(Path("eval/results/judges_opus_building.json").read_text())
    for j in judges.JUDGES:
        if not isinstance(building.get(j), dict) or building[j]["judge_models"] != [MODEL]:
            raise SystemExit(f"score the building answers for judge {j!r} first")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prompt_version": judges.PROMPT_VERSION,
           "judge_model": MODEL, "digest": f"{MODEL} (Claude API)", "runtime": "Claude API, Message Batches",
           "request": {"effort": EFFORT, "max_tokens": MAX_TOKENS, "sampling_parameters": "none sent"},
           "threshold_rule": judging.THRESHOLD_RULE,
           "thresholds": {j: building[j]["threshold_at_5"] for j in judges.JUDGES},
           "building": {j: {k: building[j][k] for k in ("runs", "no_answer", "max_input_tokens")} for j in judges.JUDGES},
           "commit": commit}
    FREEZE.write_text(json.dumps(out, indent=1) + "\n")
    return out


def score(split: str) -> dict:
    return judging.score(split, answers_dir=DIR, freeze_path=FREEZE, results_name=f"judges_opus_{split}")


UPSTREAM = re.compile(r"\bupstream\b", re.IGNORECASE)


def upstream(answers_dir: Path = DIR, out: Path | None = Path("eval/results/judges_opus_upstream.json")) -> dict:
    """Exploratory, counted after Stage 3: how many answers name "the upstream fix". Neither prompt
    mentions the real fix, so such an answer means Opus brought in what it knew of the public fix. A
    word search misses recall the judge did not name, so the counts are a floor."""
    report = {"what": "Opus answers whose one-sentence reason names the upstream fix",
              "not_part_of_the_frozen_protocol": True, "search": UPSTREAM.pattern, "answers": {}}
    for judge in judges.JUDGES:
        for split in ("building", "final"):
            path = answers_dir / f"answers_{judge}_{split}.jsonl"
            if path.exists():
                rows = list(judges.read_answers(path).values())
                report["answers"][f"{judge}, {split}"] = {
                    "answers": len(rows), "naming_the_upstream_fix": sum(
                        bool(UPSTREAM.search(json.dumps(r.get("answer")))) for r in rows)}
    if out:
        out.write_text(json.dumps(report, indent=1) + "\n")
    return report
