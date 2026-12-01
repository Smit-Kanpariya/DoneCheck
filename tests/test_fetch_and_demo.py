"""The download (without the network) and the demo's example picking."""

import http.client
import json
from pathlib import Path

import pytest

from donecheck import demo
from donecheck import fetch as fetching


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(fetching.time, "sleep", lambda s: None)


def test_download_retries_a_body_cut_short(tmp_path, monkeypatch):
    replies = [http.client.IncompleteRead(b"{"), b"{}"]
    monkeypatch.setattr(fetching, "get", lambda url: r if isinstance(r := replies.pop(0), bytes) else (_ for _ in ()).throw(r))
    path = tmp_path / "e" / "trajs" / "a.traj.json"
    assert fetching.download(("u", path, 2)) == "new"
    assert path.read_bytes() == b"{}" and not list(path.parent.glob("*.part"))
    assert fetching.download(("u", path, 2)) == "kept"


def test_download_gives_up_on_the_wrong_size(tmp_path, monkeypatch):
    monkeypatch.setattr(fetching, "get", lambda url: b"{}")
    with pytest.raises(RuntimeError, match="the listing says 5"):
        fetching.download(("u", tmp_path / "a.traj.json", 5))
    assert not (tmp_path / "a.traj.json").exists()


def test_jobs_keep_only_run_files_and_exit_statuses(tmp_path, monkeypatch):
    prefix = "bash-only/e/trajs/"
    monkeypatch.setattr(fetching, "listing", lambda p: [(prefix + "a__a-1/a__a-1.traj.json", 10),
                                                        (prefix + "exit_statuses_1.yaml", 3),
                                                        (prefix + "a__a-1/a__a-1.pred", 4), (prefix + "b/c.traj.json", 5)])
    jobs = fetching.jobs_for("e", tmp_path)
    assert [(p.relative_to(tmp_path).as_posix(), size) for _, p, size in jobs] == [
        ("e/metadata.yaml", None), ("e/per_instance_details.json", None),
        ("e/trajs/a__a-1.traj.json", 10), ("e/exit_statuses_1.yaml", 3)]


def test_main_checks_the_run_count_and_parses_every_run(tmp_path, monkeypatch):
    monkeypatch.setitem(fetching.ENTRIES, "test", ["e"])
    jobs = lambda entry, dest: [(f"u{i}", dest / entry / "trajs" / f"{i}.traj.json", None) for i in "ab"]  # noqa: E731
    monkeypatch.setattr(fetching, "jobs_for", jobs)
    monkeypatch.setattr(fetching, "get", lambda url: b"{}")
    fetching.main("test", str(tmp_path))
    (tmp_path / "e" / "trajs" / "b.traj.json").write_bytes(b"{")  # cut short, but the right count
    monkeypatch.setattr(fetching, "download", lambda job: "kept")
    with pytest.raises(ValueError):
        fetching.main("test", str(tmp_path))
    (tmp_path / "e" / "trajs" / "b.traj.json").unlink()
    with pytest.raises(SystemExit, match="1 run files on disk, but the listing has 2"):
        fetching.main("test", str(tmp_path))


def case(id, score, empty=False, tests=0):
    return {"id": id, "score": score, "facts": {"submission_empty": empty, "tests_after_last_edit": tests}}


def test_pick_skips_empty_groups_and_never_repeats_a_run():
    empty = {g: [] for g in ("caught", "missed", "false alarm", "accepted, fixed")}
    assert demo.pick(empty) == []
    cases = empty | {"missed": [case("m1", 0.2, tests=1)], "false alarm": [case(f"f{i}", 0.9) for i in range(5)]}
    assert [(g, c["id"]) for g, c in demo.pick(cases)] == [("missed", "m1"), ("false alarm", "f0"),
                                                          ("false alarm", "f1"), ("false alarm", "f2")]


def stage3_row(iid, patch, applied, first, final, fired, call=5, score=0.9):
    return {"instance_id": iid, "model": "claude-sonnet-5-5", "fold": 0, "api_calls": 12, "cost": 0.05,
            "gate_fired": fired, "first_resolved": first, "final_resolved": final,
            "grades": {"first": {"applied": applied}},
            "submissions": [{"call": call, "score": score, "flag": fired > 0, "refused": fired > 0,
                             "reasons": ["the submitted change is empty", "a <b> reason", "third", "fourth"], "patch": patch},
                            {"call": call + 4, "score": 0.1, "flag": False, "refused": False, "reasons": [],
                             "patch": "diff --git a/x b/x\n--- a/x\n+++ b/x\n-old\n+new\n+more\n"}]}


def test_stage3_picks_are_the_first_matches_in_the_run_order():
    rows = {"e1": stage3_row("e1", "", False, False, True, 1), "e2": stage3_row("e2", "", False, False, True, 1),
            "f1": stage3_row("f1", "diff --git a", True, False, False, 2), "f2": stage3_row("f2", "diff --git b", True, False, False, 1),
            "q": stage3_row("q", "diff --git c", True, False, False, 0), "n": stage3_row("n", "diff --git d", False, False, True, 1)}
    order = demo.stage3_order(list(rows))
    picks = demo.pick_stage3(rows)
    assert [label for label, _ in picks] == ["a refusal that led to a fix", "a refusal that did not"]
    assert picks[0][1]["instance_id"] == next(i for i in order if i in ("e1", "e2"))
    assert picks[1][1]["instance_id"] == next(i for i in order if i in ("f1", "f2"))
    assert demo.pick_stage3({"q": rows["q"]}) == []


def test_stage3_order_is_the_frozen_run_order():
    freeze = json.loads(Path("eval/stage3/freeze.json").read_text())
    ids = [p.stem for p in Path("eval/stage3/results/sonnet").glob("*.json")]
    assert len(ids) == 500 and demo.stage3_order(ids)[:10] == freeze["first_bugs_in_order"]


def test_stage3_card_quotes_the_run_file_and_escapes_it(tmp_path):
    run = tmp_path / "e1.traj.json"
    run.write_text(json.dumps({"messages": [
        {"role": "system", "content": "s"}, {"role": "user", "content": "task"},
        {"role": "assistant", "content": "<invoke bash>ls</invoke>\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```"},
        {"role": "user", "content": demo.REFUSED + ": reasons"},
        {"role": "assistant", "content": "THOUGHT: The diff was empty. <Let me> look.\n```bash\nls\n```"},
        {"role": "user", "content": "<returncode>0</returncode>"},
        {"role": "assistant", "content": "x" * 300 + "\n```bash\necho done\n```"}]}))
    notes = demo.agent_notes(run)
    assert notes["made_up_tool_calls"] and notes["after_refusal"] == "The diff was empty. <Let me> look."
    assert notes["last"] == "x" * 240 + "…" and demo.agent_notes(tmp_path / "absent.json") is None
    card = demo.stage3_card("a refusal that led to a fix", stage3_row("e1", "", False, False, True, 1, call=1), {0: 0.62}, notes)
    assert "an empty change (its first reply wrote out tool calls" in card and "&lt;Let me&gt;" in card
    assert "turned back: the submitted change is empty; a &lt;b&gt; reason; third." in card and "fourth" not in card
    assert "a change of 2 added and 1 removed lines in 1 file" in card and "first patch not fixed, final patch fixed" in card


def test_the_demo_reports_the_judge_arm_and_what_the_judge_remembered(tmp_path):
    from donecheck import demo
    page = demo.stage3_section(runs=tmp_path)  # no run files here, so the cards carry no quotes
    assert "fixed 17 more bugs than its first and lost 0" in page
    assert "“the upstream fix” in 411 of its 591 reasons" in page
    assert "named “the upstream fix” in 251 of its 500 reasons" in demo.frontier_sentence()
    assert "may partly remember them" in demo.frontier_sentence(upstream=tmp_path / "none.json")
