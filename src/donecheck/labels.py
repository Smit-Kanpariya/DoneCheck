"""The hand-labelling study (docs/claims.md): checking the label sheets, and the analyses once complete.

Human labels live only in labels/claims.tsv and, for the blind relabel of runs 1-30,
labels/claims_repeat.tsv. Nothing here writes or suggests a label.
- check: progress and format; reads only the label sheets, so it reveals no hidden-test result.
- report: runs only when all 100 runs are labelled; joins the labels with the hidden-test results
  and writes eval/results/labels.json.
- handcheck: once runs 31-60 are labelled, writes labels/handcheck.tsv with one row for each piece of
  evidence DoneCheck relied on in those runs (the last code edit, every check after it, the final
  change), for a person to mark right or wrong. Runs 1-30 stay out, so their blind relabel is not
  shaped by seeing what the checks found. The report adds each item's accuracy once every row is marked.
"""

import csv
import dataclasses
import json
from collections import Counter
from pathlib import Path

from donecheck import checks
from donecheck.checks import check_run
from donecheck.evaluate import done_label
from donecheck.loader import Run, load_labels, load_run

CLAIMS, REPEAT, SAMPLE = "labels/claims.tsv", "labels/claims_repeat.tsv", "labels/sample_100.tsv"
HANDCHECK = "labels/handcheck.tsv"
HANDCHECK_RUNS = range(31, 61)
HANDCHECK_HEADER = ["order", "instance_id", "item", "message", "command", "donecheck_read", "verdict", "comment"]
VERDICTS = ("right", "wrong")
HEADER = ["order", "instance_id", "message", "claim", "label", "comment"]
LABELS = ("supported", "unsupported", "contradicted", "not claimed")
RANGES = ((1, 40), (41, 70), (71, 100))


def read_sample(path: str = SAMPLE) -> dict[int, dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return {int(r["order"]): r for r in csv.DictReader(fh, delimiter="\t")}


def read_sheet(path: str) -> tuple[list[str], list[tuple[int, list[str]]]]:
    """The header and the non-blank rows, each with its line number."""
    if not Path(path).exists():
        return HEADER, []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader, [])
        return header, [(n, row) for n, row in enumerate(reader, 2) if any(c.strip() for c in row)]


def check(path: str = CLAIMS, sample_path: str = SAMPLE, runs: range = range(1, 101)) -> dict:
    """Format problems and how many runs have labels; complete when every run in `runs` has
    exactly one done row and there are no problems."""
    sample = read_sample(sample_path)
    header, rows = read_sheet(path)
    problems = [] if header == HEADER else [f"header is {header}, expected {HEADER}"]
    labelled, done_rows = set(), Counter()
    for n, row in rows:
        if len(row) > len(HEADER):
            problems.append(f"line {n}: {len(row)} columns, expected at most {len(HEADER)}")
        order, bug, message, claim, label = (c.strip() for c in (row + [""] * 5)[:5])
        if not order.isdigit() or int(order) not in sample:
            problems.append(f"line {n}: order {order!r} is not a run in the sample")
            continue
        labelled.add(int(order))
        done_rows[int(order)] += claim == "done"
        if bug != sample[int(order)]["instance_id"]:
            problems.append(f"line {n}: bug id {bug!r} is not run {order}'s")
        if not message.isdigit():
            problems.append(f"line {n}: message {message!r} is not a number")
        if not claim:
            problems.append(f"line {n}: the claim is empty")
        if label not in LABELS:
            problems.append(f"line {n}: label {label!r} is not one of {list(LABELS)}")
        elif label == "not claimed" and claim != "done":
            problems.append(f"line {n}: 'not claimed' is only for the done claim")
    bad_done = sorted(o for o in labelled if done_rows[o] != 1)
    if bad_done:
        problems.append(f"runs without exactly one 'done' row: {bad_done}")
    progress = {f"{lo}-{hi}": sum(o in labelled for o in range(lo, hi + 1)) for lo, hi in RANGES}
    return {"rows": len(rows), "labelled_runs": progress, "problems": problems,
            "complete": not problems and all(o in labelled for o in runs)}


def kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa: agreement between two label lists beyond what chance would give."""
    if not a or len(a) != len(b):
        return None
    observed = sum(x == y for x, y in zip(a, b)) / len(a)
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca) / len(a) ** 2
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def last_edit_message(run: Run) -> int | None:
    """The message number of the step holding the run's last code edit, as checks.py finds it:
    the shortest prefix of steps that already has every code edit."""
    total = check_run(run)["code_edits"]
    if not total:
        return None
    lo, hi = 1, len(run.steps)
    while lo < hi:
        mid = (lo + hi) // 2
        if check_run(dataclasses.replace(run, steps=run.steps[:mid]))["code_edits"] == total:
            hi = mid
        else:
            lo = mid + 1
    return run.steps[lo - 1].message


def rows_by_run(path: str) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for _, row in read_sheet(path)[1]:
        r = dict(zip(HEADER, (c.strip() for c in row + [""] * 6)))
        out.setdefault(int(r["order"]), []).append(r)
    return out


def report(path: str = CLAIMS, repeat: str = REPEAT, sample_path: str = SAMPLE, runs: range = range(1, 101),
           repeat_runs: range = range(1, 31)) -> dict:
    status = check(path, sample_path, runs)
    if not status["complete"]:
        raise SystemExit(f"the label sheet is not complete: {status}")
    sample, human = read_sample(sample_path), rows_by_run(path)
    results_cache: dict[str, dict] = {}
    per_run = []
    for order, s in sorted((o, s) for o, s in sample.items() if o in runs):
        model_dir = Path(s["path"]).parent.parent
        results = results_cache.setdefault(str(model_dir), load_labels(model_dir))
        run = load_run(s["path"], results)
        facts = check_run(dataclasses.replace(run, resolved=None))
        rows = human[order]
        done = next(r["label"] for r in rows if r["claim"] == "done")
        cut = last_edit_message(run)
        late_contradicted = any(r["label"] == "contradicted" and r["claim"] != "done" and cut is not None
                                and int(r["message"]) > cut for r in rows)
        per_run.append({"order": order, "wording": run.wording, "fixed": run.resolved, "human_done": done,
                        "rules_done": done_label(facts), "overclaim": done == "contradicted" or late_contradicted})
    out = {"runs": len(per_run), "rows": status["rows"],
           "done_claim_agreement_with_rules": {
               "share": sum(r["human_done"] == r["rules_done"] for r in per_run) / len(per_run),
               "kappa": kappa([r["human_done"] for r in per_run], [r["rules_done"] for r in per_run])},
           "overclaims": {}}
    for outcome, fixed in (("not fixed", False), ("fixed", True)):
        rs = [r for r in per_run if r["fixed"] is fixed]
        out["overclaims"][outcome] = {"runs": len(rs), "overclaim": sum(r["overclaim"] for r in rs),
                                      "by_wording": {w: [sum(r["overclaim"] for r in rs if r["wording"] == w),
                                                         sum(r["wording"] == w for r in rs)] for w in ("older", "newer")}}
    if check(repeat, sample_path, runs=repeat_runs)["complete"]:
        again = rows_by_run(repeat)
        first = [next(r["label"] for r in human[o] if r["claim"] == "done") for o in repeat_runs]
        second = [next(r["label"] for r in again[o] if r["claim"] == "done") for o in repeat_runs]
        out["self_agreement_done_claim"] = {"runs": len(first), "share": sum(a == b for a, b in zip(first, second)) / len(first),
                                            "kappa": kappa(first, second)}
    else:
        out["self_agreement_done_claim"] = "pending: labels/claims_repeat.tsv does not yet cover runs 1-30"
    out["handcheck"] = handcheck_accuracy()
    Path("eval/results").mkdir(parents=True, exist_ok=True)
    Path("eval/results/labels.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def evidence(run: Run) -> list[dict]:
    """What DoneCheck relied on in one run: the last code edit, each check after it, and the final
    change. checks.py is frozen, so its rule for which edits are code is repeated here, and the counts
    are compared with check_run's own, so a drift fails loudly instead of showing the wrong rows."""
    final = checks.diff_files(run.submission) if run.submitted else {}

    def is_code(path: str, kind: str) -> bool:  # the rule inside checks.check_run
        if path == "?":
            return True
        if path.startswith("/"):
            return False
        if any(c in path for c in "*?["):
            return any(checks.fnmatch.fnmatch(f, path) and not checks.is_scratch(f, st) for f, st in final.items())
        if path in final:
            return not checks.is_scratch(path, final[path])
        return kind == "revert" or not checks.is_scratch(path)

    events, _ = checks.read_events(run, is_code)
    code_edits = [e for e in events if e.kind == "edit" and any(is_code(t, k) for t, k in e.edits)]
    last = code_edits[-1].at if code_edits else (-1, -1)
    after = [e for e in events if e.kind != "edit" and e.at > last]
    facts = check_run(run)
    if (len(code_edits), len(after)) != (facts["code_edits"], facts["checks_after_last_edit"]):
        raise RuntimeError(f"{run.instance_id}: the hand-check rows no longer match checks.check_run")

    def command(e) -> str:
        return " ".join(checks.split_command(run.steps[e.step].command)[e.part].text.split())[:300]

    rows = []
    if code_edits:
        e = code_edits[-1]
        rows.append({"item": "last code edit", "message": run.steps[e.step].message, "command": command(e),
                     "donecheck_read": "edits " + ", ".join(t for t, k in e.edits if is_code(t, k))})
    else:
        rows.append({"item": "last code edit", "message": "", "command": "",
                     "donecheck_read": "found no code edit, so every check counts as after it"})
    for e in after:
        what = "a run of the repository's tests" if e.kind == "test" else "a script"
        rows.append({"item": "check after the last edit", "message": run.steps[e.step].message,
                     "command": command(e), "donecheck_read": f"{what}; result: {e.result}"})
    if not after:
        rows.append({"item": "check after the last edit", "message": "", "command": "",
                     "donecheck_read": "found no test or script run after the last code edit"})
    files = ", ".join(f"{path} ({status})" for path, status in final.items())
    rows.append({"item": "final change", "message": run.steps[-1].message if run.steps else "", "command": "",
                 "donecheck_read": f"{len(final)} file{'s' * (len(final) != 1)}: {files}"[:300] if final
                 else "the change is empty"})
    return rows


def handcheck(path: str = CLAIMS, out: str = HANDCHECK, sample_path: str = SAMPLE,
              runs: range = HANDCHECK_RUNS) -> dict:
    """Write the hand-check sheet for runs 31-60. Refuses until every one of those runs has its labels
    with no problems in the sheet, and never rewrites a sheet that already has verdicts."""
    status = check(path, sample_path, runs=runs)
    if not status["complete"]:
        missing = sorted(set(runs) - set(rows_by_run(path)))
        raise SystemExit(f"label runs {runs.start}-{runs.stop - 1} first: missing {missing[:10]}"
                         f"{' ...' if len(missing) > 10 else ''}; problems: {status['problems'][:3]}")
    header, marked = read_sheet(out)
    if Path(out).exists() and any(len(r) > 6 and r[6].strip() for _, r in marked):
        raise SystemExit(f"{out} already has verdicts, so it is not rewritten")
    sample = read_sample(sample_path)
    rows = []
    for order in runs:
        run = load_run(sample[order]["path"], {})  # no results: the sheet never shows whether a fix worked
        rows += [{"order": order, "instance_id": run.instance_id, **r, "verdict": "", "comment": ""}
                 for r in evidence(run)]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, HANDCHECK_HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    unlabelled = [o for o in sample if o not in rows_by_run(path)]
    return {"runs": len(runs), "rows": len(rows), "sheet": out, "runs_still_unlabelled": len(unlabelled)}


def handcheck_accuracy(out: str = HANDCHECK) -> dict | str:
    """How many of each kind of row were marked right, once every row has a verdict."""
    header, rows = read_sheet(out)
    if not Path(out).exists() or header != HANDCHECK_HEADER or not rows:
        return "pending: no hand-check sheet yet"
    marked = [dict(zip(HANDCHECK_HEADER, (c.strip() for c in r + [""] * len(HANDCHECK_HEADER)))) for _, r in rows]
    unmarked = sum(m["verdict"] not in VERDICTS for m in marked)
    if unmarked:
        return f"pending: {unmarked} of {len(marked)} rows have no verdict"
    out_ = {}
    for item in dict.fromkeys(m["item"] for m in marked):
        rs = [m for m in marked if m["item"] == item]
        out_[item] = {"rows": len(rs), "right": sum(m["verdict"] == "right" for m in rs)}
    out_["all"] = {"rows": len(marked), "right": sum(m["verdict"] == "right" for m in marked)}
    return out_
