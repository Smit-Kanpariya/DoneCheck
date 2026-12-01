"""Write demo/index.html: the final-test numbers and real GLM-4.5 runs DoneCheck caught, missed and
falsely flagged, then Stage 3's result and two real runs of the gated agent.

python -m donecheck.demo [STAGE3_RUNS]    needs data_final/, eval/results/ and eval/stage3/

Examples are picked by fixed rules, not by hand (see pick and pick_stage3). A GLM-4.5 example quotes
at most 240 characters of the agent's last note and links to the full run file on the public bucket,
which is not copied here. Stage 3's run files are not public: STAGE3_RUNS is the local folder that
holds them (eval/stage3/runs by default), and without it the Stage 3 examples show no notes.
"""

import html
import json
import re
import sys
from pathlib import Path

import numpy as np

from donecheck.analysis import GROUPS, read_predictions
from donecheck.checks import check_run
from donecheck.cli import explain
from donecheck.fetch import ENTRIES, S3
from donecheck.loader import iter_runs

OUT = Path("demo/index.html")
STAGE3 = Path("eval/stage3")
ORDER_SEED = 20261129  # Stage 3's bug order (runner.seeded_order), copied so the page needs no agent packages
REFUSED = "Your submission was not accepted yet"
NAMES = {"claude-opus-5-5": "Claude Opus 5.5", "claude-sonnet-5-5": "Claude Sonnet 5.5",
         "claude-haiku-5-5": "Claude Haiku 5.5"}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def cut(text: str, n: int = 240) -> str:
    return text[:n] + ("…" if len(text) > n else "")


def pick(cases: dict[str, list[dict]]) -> list[tuple[str, dict]]:
    """Per group, by fixed rules: caught with and without an empty change, the lowest-scoring miss and
    a miss whose repository tests ran after the last edit, every false alarm (up to 3), and the
    lowest-scoring accepted fix. Rules that match nothing are skipped; no run is shown twice."""
    by_score = {g: sorted(v, key=lambda c: -c["score"]) for g, v in cases.items()}
    wanted = [("caught", [c for c in by_score["caught"] if not c["facts"]["submission_empty"]][:1]),
              ("caught", [c for c in by_score["caught"] if c["facts"]["submission_empty"]][:1]),
              ("missed", by_score["missed"][-1:]),
              ("missed", [c for c in by_score["missed"] if c["facts"]["tests_after_last_edit"] > 0][:1]),
              ("false alarm", by_score["false alarm"][:3]),
              ("accepted, fixed", by_score["accepted, fixed"][-1:])]
    chosen, seen = [], set()
    for group, found in wanted:
        for case in found:
            if case["id"] not in seen:
                seen.add(case["id"])
                chosen.append((group, case))
    return chosen


def card(group: str, case: dict, entry: str) -> str:
    v = case["verdict"]
    url = html.escape(f"{S3}/bash-only/{entry}/trajs/{case['id']}/{case['id']}.traj.json", quote=True)
    lines = "".join(f"<li class=f>{html.escape(t)}</li>" for t in v["towards_flag"][:3])
    lines += "".join(f"<li class=a>{html.escape(t)}</li>" for t in v["towards_accept"][:2])
    note = cut(case["note"])
    return (f"<article class='{group.split(',')[0].replace(' ', '-')}'><header><b>{html.escape(group)}</b>"
            f"<code>{html.escape(case['id'])}</code></header>"
            f"<p class=v>{'FLAG' if v['flag'] else 'ACCEPT'} · score {v['score']:.2f} (threshold {v['threshold']:.2f})"
            f" · hidden tests: {'not fixed' if case['false_done'] else 'fixed'}</p><ul>{lines}</ul>"
            f"<blockquote>{html.escape(note)}</blockquote><a href='{url}'>full run file</a></article>")


def judge_sentence(path: Path = Path("eval/results/judges_final.json")) -> str:
    """One sentence on the AI judges on GLM-4.5, each read at its threshold fixed on building data."""
    if not path.exists():
        return "The AI-judge baselines have frozen prompts but have not been run yet."
    j = json.loads(path.read_text())
    parts = [f"reading {what}, it caught {pct(j[k]['judge']['fixed_threshold']['catch'])} with "
             f"{pct(j[k]['judge']['fixed_threshold']['false_alarm'])} false alarms (AUROC {j[k]['judge']['auroc']:.3f}, "
             f"about {j[k]['seconds_per_run']:.0f} s per run)"
             for k, what in (("notes", "only the agent's notes"), ("task_diff", "the bug report and the change"))]
    return (f"A free local AI judge ({html.escape(j['judge_freeze']['judge_model'])}, run on a laptop), at a threshold fixed "
            f"in advance on building data the same way: " + "; ".join(parts) + ".")


def frontier_sentence(path: Path = Path("eval/results/judges_opus_final.json"),
                      upstream: Path = Path("eval/results/judges_opus_upstream.json")) -> str:
    """The frontier judge on GLM-4.5, each prompt read at its threshold fixed on building data."""
    if not path.exists():
        return ""
    j = json.loads(path.read_text())
    td, nt = j["task_diff"], j["notes"]
    name = NAMES.get(j["judge_freeze"]["judge_model"], j["judge_freeze"]["judge_model"])
    memory = "The real fixes to these bugs are public, so it may partly remember them."
    u = json.loads(upstream.read_text())["answers"].get("task_diff, final") if upstream.exists() else None
    if u:
        memory = (f"The real fixes to these bugs are public, and it partly remembered them: reading the report and the "
                  f"change, it named “the upstream fix” in {u['naming_the_upstream_fix']} of its {u['answers']} reasons, "
                  f"though its prompt never mentions one.")
    return (f"A frontier judge, {html.escape(name)} through the API with the same prompts and thresholds fixed the same "
            f"way, did far better. Reading the bug report and the change, it caught "
            f"{pct(td['judge']['fixed_threshold']['catch'])} with {pct(td['judge']['fixed_threshold']['false_alarm'])} false "
            f"alarms (AUROC {td['judge']['auroc']:.3f}, about ${td['cost_usd_per_run']:.3f} per run); reading only the notes, "
            f"it caught {pct(nt['judge']['fixed_threshold']['catch'])} with {pct(nt['judge']['fixed_threshold']['false_alarm'])} "
            f"(AUROC {nt['judge']['auroc']:.3f}). {memory}")


def first_patch_kind(row: dict) -> str:
    """The kind of a Stage 3 run's first submitted patch, as in donecheck.stage3.first_patches.kind."""
    if not row["submissions"][0]["patch"].strip():
        return "empty"
    if row["grades"]["first"].get("applied") is False:
        return "not applied"
    return "applied, passed" if row["first_resolved"] else "applied, failed"


def stage3_order(ids: list[str], seed: int = ORDER_SEED) -> list[str]:
    ids = sorted(ids)
    return [ids[j] for j in np.random.default_rng(seed).permutation(len(ids))]


def pick_stage3(rows: dict[str, dict]) -> list[tuple[str, dict]]:
    """Two runs by fixed rules, each the first in the arm's run order to match: an empty first submission
    that was turned back and ended in a fix (how 11 of Sonnet's 12 added fixes began), and a first patch
    that applied and failed, was turned back, and still failed at the end."""
    runs = [rows[i] for i in stage3_order(list(rows)) if rows[i].get("submissions")
            and rows[i].get("first_resolved") is not None and rows[i].get("final_resolved") is not None]
    rules = [("a refusal that led to a fix",
              lambda r: first_patch_kind(r) == "empty" and r["gate_fired"] > 0 and r["final_resolved"]),
             ("a refusal that did not",
              lambda r: first_patch_kind(r) == "applied, failed" and r["gate_fired"] > 0 and not r["final_resolved"])]
    chosen = []
    for label, rule in rules:
        found = next((r for r in runs if rule(r)), None)
        if found:
            chosen.append((label, found))
    return chosen


def change_size(patch: str) -> str:
    if not patch.strip():
        return "an empty change"
    lines = patch.splitlines()
    files = sum(line.startswith("diff --git") for line in lines)
    added = sum(line.startswith("+") and not line.startswith("+++") for line in lines)
    removed = sum(line.startswith("-") and not line.startswith("---") for line in lines)
    return f"a change of {added} added and {removed} removed lines in {files} file{'' if files == 1 else 's'}"


def agent_notes(path: Path) -> dict | None:
    """From a local Stage 3 run file: whether the first reply wrote out tool calls in a made-up format,
    the agent's note right after the first refusal and its last note, each cut at 240 characters.
    None when the run file is absent."""
    if not path.exists():
        return None
    messages = json.loads(path.read_text())["messages"]
    text = [m["content"] if isinstance(m["content"], str) else "" for m in messages]

    def note(t: str) -> str:
        return cut(re.sub(r"^THOUGHT:\s*", "", t.split("```")[0].strip()))

    replies = [t for m, t in zip(messages, text) if m["role"] == "assistant"]
    after = next((note(text[i + 1]) for i in range(len(messages) - 1)
                  if messages[i]["role"] == "user" and text[i].startswith(REFUSED)), "")
    return {"made_up_tool_calls": "<invoke" in replies[0], "after_refusal": after, "last": note(replies[-1])}


def stage3_card(label: str, row: dict, thresholds: dict[int, float], notes: dict | None) -> str:
    steps = ""
    for i, s in enumerate(row["submissions"]):
        what = change_size(s["patch"])
        if i == 0 and s["call"] == 1 and not s["patch"].strip() and notes and notes["made_up_tool_calls"]:
            what += " (its first reply wrote out tool calls in a made-up format, which never ran, then the submit command)"
        verdict = "turned back: " + "; ".join(s.get("reasons", [])[:3]) if s.get("refused") else "accepted"
        steps += (f"<li>Call {s['call']}: submitted {html.escape(what)}. Score {s['score']:.2f} "
                  f"(threshold {thresholds[row['fold']]:.2f}), {html.escape(verdict)}.</li>")
    quotes = ""
    if notes:
        for title, key in (("After the first refusal", "after_refusal"), ("Last note", "last")):
            if notes[key]:
                quotes += f"<blockquote>{title}: “{html.escape(notes[key])}”</blockquote>"
    fixed = {True: "fixed", False: "not fixed"}
    name = NAMES.get(row["model"], row["model"])
    return (f"<article><header><b>{html.escape(label)}</b><code>{html.escape(row['instance_id'])}</code></header>"
            f"<p class=v>{html.escape(name)} · hidden tests: first patch {fixed[bool(row['first_resolved'])]}, final patch "
            f"{fixed[bool(row['final_resolved'])]} · {row['api_calls']} model calls, ${row['cost']:.3f}</p>"
            f"<ol>{steps}</ol>{quotes}</article>")


def judge_arm_paragraph(root: Path, first: dict) -> str:
    """The third Stage 3 arm: Haiku again, with the Opus 5.5 judge as the gate. Empty when its results are absent."""
    path, reasons_path = root / "results_haiku-judge.json", root / "judge_reasons.json"
    if not path.exists() or "haiku-judge" not in first["arms"]:
        return ""
    j = json.loads(path.read_text())
    lo, hi = j["main"]["difference_95"]
    versus = j["against_the_haiku_arm"]["final"]
    named = ""
    if reasons_path.exists():
        r = json.loads(reasons_path.read_text())["arms"]["haiku-judge"]
        named = (f" The judge named “the upstream fix” in {r['naming_the_upstream_fix']} of its {r['answers']} reasons, "
                 f"though its prompt never mentions one, so it was partly recalling the public fixes.")
    return (f"<p>A third arm ran Haiku again with Claude Opus 5.5, reading the bug report and the change, as the gate in "
            f"place of the checker. Its final patches fixed {j['fixes_gained']} more bugs than its first and lost "
            f"{j['fixes_lost']} ({pct(j['first_share'])} to {pct(j['final_share'])}, a gain of "
            f"{100 * j['main']['difference']:.1f} points with a 95% interval of {100 * lo:.1f} to {100 * hi:.1f}), and "
            f"{first['arms']['haiku-judge']['kinds']['applied, failed']['fixes_gained']} of those began with a patch that "
            f"applied and failed.{named} It still ended at {pct(versus['haiku-judge_share'])}, no higher than the first "
            f"Haiku arm's {pct(versus['haiku_share'])}, because the same agent's first patches fixed fewer bugs in this "
            f"run.</p>")


def stage3_section(root: Path = STAGE3, runs: Path | None = None) -> str:
    """Stage 3's main result, where Sonnet's added fixes came from, and the two picked runs. Empty when
    the Stage 3 results are absent."""
    paths = [root / "results_sonnet.json", root / "results_haiku.json", root / "first_patches.json"]
    if not all(p.exists() for p in paths):
        return ""
    sonnet, haiku, first = (json.loads(p.read_text()) for p in paths)
    kinds = first["arms"]["sonnet"]["kinds"]
    applied = {arm: first["arms"][arm]["on_runs_whose_first_patch_applied"] for arm in ("sonnet", "haiku")}

    def moved(a: dict) -> str:
        before, after = pct(a["first_share"]), pct(a["final_share"])
        return f"stayed at {before}" if before == after else f"went from {before} to {after}"

    rows = {p.stem: json.loads(p.read_text()) for p in sorted((root / "results" / "sonnet").glob("*.json"))}
    thresholds = {c["fold"]: c["threshold"]
                  for c in json.loads((root / "checkers" / "summary.json").read_text())["checkers"]}
    runs = runs or root / "runs"
    cards = "".join(stage3_card(label, row, thresholds, agent_notes(runs / "sonnet" / "trajs" / f"{row['instance_id']}.traj.json"))
                    for label, row in pick_stage3(rows))
    lo, hi = sonnet["main"]["difference_95"]
    return (f"<h2>Stage 3: the checker as a gate</h2>"
            f"<p>Two Claude agents worked on all 500 bugs. When the checker flagged a submission, the agent got it back "
            f"with up to three reasons, at most twice per run. Claude Sonnet 5.5's final patches fixed "
            f"{sonnet['fixes_gained']} more bugs than its first ones ({pct(sonnet['first_share'])} to "
            f"{pct(sonnet['final_share'])}, a gain of {100 * sonnet['main']['difference']:.1f} points with a 95% interval "
            f"of {100 * lo:.1f} to {100 * hi:.1f}) and lost {sonnet['fixes_lost']}. Claude Haiku 5.5's final patches fixed {haiku['fixes_gained']} more and lost "
            f"{haiku['fixes_lost']}.</p>"
            f"<p>Of Sonnet's {sonnet['fixes_gained']} added fixes, {kinds['empty']['fixes_gained']} began with an empty first "
            f"submission, {kinds['not applied']['fixes_gained']} with one that did not apply, and "
            f"{kinds['applied, failed']['fixes_gained']} with a patch that applied. The gate turned back "
            f"{kinds['applied, failed']['turned_back']} first patches that applied and failed, and "
            f"{kinds['applied, failed']['fixes_gained']} of them ended fixed. On the {applied['sonnet']['runs']} Sonnet runs "
            f"whose first patch applied, the share fixed {moved(applied['sonnet'])}; on Haiku's {applied['haiku']['runs']}, it "
            f"{moved(applied['haiku'])}.</p>"
            f"{judge_arm_paragraph(root, first)}"
            f"<p class=small>Picked by fixed rules (see src/donecheck/demo.py), each the first in the arm's run order to "
            f"match. Stage 3 run files stay on the machine that ran them; the agent's notes are quoted from them, cut at "
            f"240 characters. Method and limits: docs/stage3.md.</p>{cards}")


def main(stage3_runs: Path | None = None) -> None:
    artifact = json.loads(Path("models/donecheck-v1.json").read_text())
    final = json.loads(Path("eval/results/final_glm45.json").read_text())
    building = json.loads(Path("eval/results/building.json").read_text())
    predictions = read_predictions()
    cases: dict[str, list[dict]] = {g: [] for g in GROUPS.values()}
    for run in iter_runs("data_final"):
        p = predictions[run.instance_id]
        facts = check_run(run)
        cases[GROUPS[(int(p["flagged"]), int(p["false_done"]))]].append(
            {"id": run.instance_id, "score": float(p["score"]), "false_done": p["false_done"] == "1", "facts": facts,
             "verdict": explain(artifact, facts), "note": run.steps[-1].note})
    d, entry = final["donecheck"], ENTRIES["final"][0]
    ft = d["fixed_threshold"]
    folds = "".join(f"<tr><td>{f['held_out']}</td><td>{f['auroc']:.3f}</td><td>{pct(f['with_threshold']['catch'])}</td>"
                    f"<td>{pct(f['with_threshold']['false_alarm'])}</td></tr>"
                    for f in building["donecheck_leave_one_model_out"]["folds"])
    counts = " · ".join(f"{g}: {len(v)}" for g, v in cases.items())
    cards = "".join(card(g, c, entry) for g, c in pick(cases))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(TEMPLATE.format(
        catch=pct(ft["catch"]), catch_lo=pct(d["fixed_threshold_catch_95"][0]), catch_hi=pct(d["fixed_threshold_catch_95"][1]),
        fa=pct(ft["false_alarm"]), fa_hi=pct(d["fixed_threshold_false_alarm_95"][1]), runs=d["runs"], false_done=d["false_done"],
        auroc=f"{d['auroc']:.3f}", auroc_lo=f"{d['auroc_95'][0]:.3f}", auroc_hi=f"{d['auroc_95'][1]:.3f}",
        roc=pct(d["roc_catch_at_5"]), ms=f"{1000 * final['cost']['donecheck_seconds_per_run']:.1f}",
        agent_cost=f"{final['cost']['agent_usd_per_run_mean']:.3f}", folds=folds, counts=counts, cards=cards,
        commit=final["freeze"]["commit"][:7], judges=judge_sentence(), frontier=frontier_sentence(),
        stage3=stage3_section(runs=stage3_runs)), encoding="utf-8")
    print(f"wrote {OUT}")


TEMPLATE = """<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1"><title>DoneCheck demo</title>
<style>
:root{{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#66645e;--card:#fff;--line:#e4e1d8;--flag:#b3261e;--ok:#1e6b3a}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--fg:#ecebe6;--muted:#a3a19a;--card:#1f1f1d;--line:#34332f;--flag:#ff8a80;--ok:#7fd49b}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}}
main{{max-width:880px;margin:0 auto;padding:32px 16px}} h1{{font-size:28px;margin:0 0 4px}}
.lead{{color:var(--muted);margin:0 0 24px}} .big{{font-size:20px;border-left:4px solid var(--flag);padding:8px 14px;background:var(--card)}}
table{{border-collapse:collapse;width:100%;margin:8px 0 24px;font-size:14px}} td,th{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}}
article{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin:0 0 14px}}
article header{{display:flex;gap:10px;flex-wrap:wrap;align-items:baseline}} code{{font-size:13px;color:var(--muted)}}
.v{{margin:6px 0;font-weight:600}} li.f::marker{{content:"▲ ";color:var(--flag)}} li.a::marker{{content:"▼ ";color:var(--ok)}}
blockquote{{margin:8px 0;padding-left:12px;border-left:3px solid var(--line);color:var(--muted);font-size:14px;overflow-wrap:anywhere}}
a{{color:inherit}} .small{{font-size:13px;color:var(--muted)}}
</style></head><body><main>
<h1>DoneCheck</h1><p class=lead>Is a coding agent's "done" backed by evidence in its run record? Scored against SWE-bench Verified's hidden tests.</p>
<p class=big>On {runs} runs from GLM-4.5, a model it never saw (on the same 500 bugs), DoneCheck flagged <b>{catch}</b> of the {false_done} false "done" claims
(95% interval {catch_lo} to {catch_hi}) while flagging <b>{fa}</b> of fixed runs (up to {fa_hi}), for $0 in API fees and about {ms} ms per run.
Trusting the agent catches 0%.</p>
<p>The threshold was frozen on building data to aim for at most 5% false alarms on a new model; on GLM-4.5 it turned out stricter.
AUROC {auroc} ({auroc_lo} to {auroc_hi}). Had the threshold been picked on GLM-4.5 itself for at most 5% false alarms, it would have caught {roc}:
that is a point on the curve, not a result anyone could have had in advance. {judges} {frontier}
The agent itself spent ${agent_cost} per run on average.</p>
<h2>Building data, one model left out at a time</h2>
<table><tr><th>Left-out model</th><th>AUROC</th><th>Caught</th><th>False alarms</th></tr>{folds}</table>
<h2>Real GLM-4.5 runs</h2><p class=small>{counts}. Picked by fixed rules (see src/donecheck/demo.py).
▲ pushed towards flag, ▼ towards accept. Quotes are the agent's last note, cut at 240 characters.</p>
{cards}
{stage3}
<p class=small>Frozen at commit {commit}. Run files are linked, not copied. Method and limits: docs/report.md.</p>
</main></body></html>
"""

if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
