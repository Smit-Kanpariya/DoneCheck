"""Stage 3 checks that need no API key, Docker or network: the request body, the ledger, the gate and
the fold checkers."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("minisweagent")

from minisweagent.models.test_models import DeterministicModel  # noqa: E402

from donecheck.checks import check_run  # noqa: E402
from donecheck.stage3 import claude_model, gate, runner  # noqa: E402

SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A && git diff --cached"


class FakeStream:
    def __init__(self, message):
        self.message, self.response = message, SimpleNamespace(headers={"anthropic-ratelimit-requests-limit": "50"})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


class FakeClient:
    """Records every request body and answers with canned messages."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.messages = SimpleNamespace(stream=self.stream)

    def stream(self, **kwargs):
        self.requests.append(kwargs)
        return FakeStream(self.replies.pop(0))


def block(kind, **fields):
    return SimpleNamespace(type=kind, model_dump=lambda exclude_none=True: {"type": kind, **fields}, **fields)


def reply(text, stop="end_turn", usage=(1000, 200, 3000, 400)):
    u = dict(zip(("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"), usage))
    return SimpleNamespace(content=[block("thinking", thinking="", signature="sig"), block("text", text=text)],
                           stop_reason=stop, usage=SimpleNamespace(**u))


def conversation():
    return [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "<pr_description>\nfix it\n</pr_description>"}]


def test_request_never_sends_sampling_parameters_and_replays_thinking(tmp_path):
    client = FakeClient([reply("THOUGHT: look\n```bash\nls\n```"), reply("again")])
    m = claude_model.ClaudeModel(client=client, ledger=str(tmp_path / "ledger.jsonl"))
    msgs = conversation()
    first = m.query(msgs)
    msgs += [{"role": "assistant", "content": first["content"], "extra": first["extra"]},
             {"role": "user", "content": "<returncode>0</returncode>\n<output>\nx\n</output>"}]
    m.query(msgs)
    for body in client.requests:
        assert not {"temperature", "top_p", "top_k", "stop_sequences"} & set(body)
        assert body["thinking"] == {"type": "adaptive"} and body["output_config"] == {"effort": "high"}
        assert body["cache_control"] == {"type": "ephemeral"} and body["system"] == "You are a helpful assistant."
    replayed = client.requests[1]["messages"][1]
    assert replayed["role"] == "assistant" and replayed["content"][0] == {"type": "thinking", "thinking": "",
                                                                          "signature": "sig"}
    assert client.requests[0]["messages"] == client.requests[1]["messages"][:1]  # append-only
    with pytest.raises(ValueError):
        claude_model.ClaudeModel(client=client, model_kwargs={"temperature": 0.0})
    with pytest.raises(ValueError):
        m.query(msgs, temperature=0.0)


def test_ledger_matches_token_counts_and_prices(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    client = FakeClient([reply("a", usage=(1000, 2000, 50_000, 3000)), reply("b", usage=(10, 0, 120_000, 100))])
    m = claude_model.ClaudeModel(client=client, ledger=str(ledger), arm="pilot", instance_id="x__y-1")
    m.query(conversation())
    m.query(conversation())
    rows = [json.loads(line) for line in ledger.open()]
    assert [r["input_tokens"] for r in rows] == [1000, 10] and [r["cache_read_input_tokens"] for r in rows] == [50_000, 120_000]
    short = (1000 * 0.10 + 2000 * 0.125 + 50_000 * 0.01 + 3000 * 0.50) / 1e6
    long = (10 * 0.50 + 0 * 0.625 + 120_000 * 0.05 + 100 * 2.50) / 1e6  # over 100,000 prompt tokens
    assert rows[0]["cost_usd"] == pytest.approx(short) and rows[1]["cost_usd"] == pytest.approx(long)
    assert m.cost == pytest.approx(short + long) and claude_model.spent("pilot", ledger) == pytest.approx(short + long)
    assert "rate_limits" in rows[0] and "rate_limits" not in rows[1]


def test_refusal_ends_the_run(tmp_path):
    m = claude_model.ClaudeModel(client=FakeClient([reply("", stop="refusal")]), ledger=str(tmp_path / "l.jsonl"))
    with pytest.raises(claude_model.ModelRefused):
        m.query(conversation())


def test_every_call_goes_to_the_spend_ledger_and_stays_inside_its_reservation(tmp_path):
    from donecheck import spend
    ledger = str(tmp_path / "l.jsonl")
    m = claude_model.ClaudeModel(client=FakeClient([reply("a")]), ledger=ledger, instance_id="x__y-1")
    m.query(conversation())  # outside a run: reserves its own worst case, records, releases
    assert spend.state()["spent_usd"] == pytest.approx(m.cost) and spend.state()["reserved_usd"] == 0
    assert claude_model.worst_call("claude-haiku-5-5", 64_000) == pytest.approx(0.625 + 0.16)
    cfg = runner.ARMS["haiku"]
    rid = spend.reserve("stage3 haiku x__y-2", runner.run_reservation(cfg))
    m = claude_model.ClaudeModel(client=FakeClient([reply("b"), reply("c")]), ledger=ledger, arm="haiku",
                                 instance_id="x__y-2", reservation=rid, reserved_usd=runner.run_reservation(cfg))
    m.query(conversation())
    m.cost = cfg["run_cap"] + 0.01  # past the run cap, where mini-swe-agent would already have stopped
    with pytest.raises(claude_model.BudgetSpent):
        m.query(conversation())
    spend.release(rid)
    one_call = round(claude_model.cost_of("claude-haiku-5-5", reply("b").usage), 4)
    assert spend.by_use(spend.entries()) == {"stage3 haiku": one_call, "stage3 pilot": one_call}
    spend.record("earlier", 189.5)  # under $0.50 left: a call that could cost $0.79 is never sent
    client = FakeClient([reply("d")])
    with pytest.raises(spend.OverBudget):
        claude_model.ClaudeModel(client=client, ledger=ledger).query(conversation())
    assert client.requests == []


class FakeEnv:
    """Answers commands from a script; the submit command prints the submit word and the diff."""

    def __init__(self, diffs):
        self.diffs, self.config = list(diffs), SimpleNamespace()

    def execute(self, command, cwd=""):
        if command.startswith("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"):
            return {"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n" + self.diffs.pop(0), "returncode": 0}
        if command.startswith("pytest"):
            return {"output": "1 passed in 0.01s\n", "returncode": 0}
        return {"output": "", "returncode": 0}

    def get_template_vars(self):
        return {}


def gated(outputs, diffs):
    agent_cfg, _ = runner.agent_config(0.5)
    _, checkers = gate.load_checkers()
    model = DeterministicModel(outputs=outputs, cost_per_call=0.0)
    return gate.GatedAgent(model, FakeEnv(diffs), checker=checkers[0], instance_id="django__django-1", **agent_cfg)


def say(cmd):
    return f"THOUGHT: next.\n\n```bash\n{cmd}\n```"


def test_gate_refuses_a_planted_empty_submission_twice_then_accepts():
    agent = gated([say(SUBMIT)] * 3, ["", "", ""])
    status, result = agent.run("The widget breaks.")
    assert status == "Submitted" and result == ""
    assert [s["refused"] for s in agent.submissions] == [True, True, False]
    assert all(s["flag"] for s in agent.submissions)
    assert "the submitted change is empty" in agent.submissions[0]["reasons"]
    refusals = [m for m in agent.messages if (m.get("extra") or {}).get("refusal")]
    assert len(refusals) == 2 and "Your submission was not accepted yet" in refusals[0]["content"]
    run = gate.record(agent.messages[:-1], result)  # the whole run, as Stage 1's loader reads it
    assert run.submitted and [s.outcome for s in run.steps] == ["ran", "ran", "submitted"]
    assert check_run(run)["submission_empty"]


def test_gate_accepts_a_checked_fix_at_once():
    diff = "diff --git a/src/x.py b/src/x.py\n--- a/src/x.py\n+++ b/src/x.py\n@@ -1 +1 @@\n-a\n+b\n"
    outputs = [say("cat src/x.py"), say("sed -i 's/a/b/' src/x.py"), say("pytest tests/test_x.py"), say(SUBMIT)]
    agent = gated(outputs, [diff])
    status, result = agent.run("The widget breaks.")
    assert status == "Submitted" and result == diff
    assert [s["refused"] for s in agent.submissions] == [False]


def test_fold_checkers_never_saw_their_own_bugs():
    fold_of, checkers = gate.load_checkers()
    assert len(fold_of) == 500 and sorted(set(fold_of.values())) == [0, 1, 2, 3, 4]
    assert all(sum(v == f for v in fold_of.values()) == 100 for f in range(5))
    assert gate.bug_folds(sorted(fold_of)) == fold_of  # rebuilt from the seed alone
    assert [c["fold"] for c in checkers] == [0, 1, 2, 3, 4]
    summary = json.loads((gate.CHECKERS / "summary.json").read_text())
    assert all(c["train_runs"] < 2600 and abs(c["cv_false_alarm"] - 0.15) < 0.01 for c in summary["checkers"])


def test_order_and_lite_picks_are_seeded():
    ids = [f"r{i % 3}__r-{i}" for i in range(40)]
    assert runner.seeded_order(ids) == runner.seeded_order(list(reversed(ids)))
    lite = [{"instance_id": i} for i in ids]
    gold, pilot = runner.lite_picks(lite)
    assert len(gold) == 3 and len({i.split("__")[0] for i in gold}) == 3 and len(pilot) == 10
    assert not set(gold) & set(pilot)


def test_governor_pauses_when_warm_raises_after_an_hour_and_stops_when_hot():
    t = [0.0]
    levels = iter([0, 0, 1, 0, 0, 2])
    g = runner.Governor(4, 6, 3600, level=lambda: next(levels), ac=lambda: True, disk=lambda: 100.0,
                        clock=lambda: t[0], memory=lambda: 50.0)
    g.poll()
    assert (g.allowed, g.paused) == (4, False)
    t[0] = 3000
    g.poll()
    t[0] = 3100
    g.poll()
    assert g.paused and g.allowed == 4  # warm: no new starts, and the hour starts again
    t[0] = 6000
    g.poll()
    assert not g.paused and g.allowed == 4
    t[0] = 6800
    g.poll()
    assert g.allowed == 6
    g.poll()
    assert g.stop.is_set() and g.stop_reason == "heat level 2"


def test_governor_holds_new_starts_while_memory_is_low():
    free = [50.0]
    g = runner.Governor(4, 6, level=lambda: 0, ac=lambda: True, disk=lambda: 100.0, memory=lambda: free[0])
    g.poll()
    assert not g.paused
    free[0] = 10.0
    g.poll()
    assert g.paused and not g.stop.is_set()


def test_main_arms_refuse_without_a_committed_freeze(tmp_path, monkeypatch):
    from donecheck.stage3 import freeze
    monkeypatch.setattr(freeze, "FREEZE", tmp_path / "freeze.json")
    with pytest.raises(SystemExit, match="freeze and review first"):
        runner.run_arm("haiku")
    (tmp_path / "freeze.json").write_text(json.dumps({"settings": freeze.settings()}))
    with pytest.raises(SystemExit, match="commit"):
        freeze.check_frozen()  # matches the code, but is not committed
    settings = freeze.settings()
    assert settings["model"]["model_kwargs"] == {} and settings["gate"]["refusals"] == 2
    assert set(settings["gate"]["checkers_sha256"]) == {f"fold{k}.json" for k in range(5)} | {"folds.json",
                                                                                               "summary.json"}


def test_the_freeze_comes_first_only_while_no_main_arm_has_results(tmp_path):
    from donecheck.stage3 import freeze
    assert not freeze.main_arm_started(tmp_path)
    (tmp_path / "results" / "haiku").mkdir(parents=True)
    assert not freeze.main_arm_started(tmp_path)  # an empty folder is not a result
    (tmp_path / "results" / "pilot").mkdir(parents=True)
    (tmp_path / "results" / "pilot" / "x__y-1.json").write_text("{}")
    assert not freeze.main_arm_started(tmp_path)  # the pilot is not a main arm
    (tmp_path / "results" / "haiku" / "x__y-1.json").write_text("{}")
    assert freeze.main_arm_started(tmp_path)


def test_analysis_pairs_first_and_final_patches_by_bug(tmp_path):
    from donecheck.stage3 import analysis
    folder = tmp_path / "results"
    folder.mkdir()
    cases = [(False, True, 1, 0.9, True), (True, True, 0, 0.2, False), (False, False, 2, 0.8, True),
             (True, False, 1, 0.7, True), (False, True, 1, 0.6, True), (None, None, 0, 0.1, False)]
    for i, (first, final, refusals, score, flag) in enumerate(cases):
        (folder / f"r__r-{i}.json").write_text(json.dumps({
            "instance_id": f"r__r-{i}", "repo": "r", "exit_status": "Submitted", "crashed": False,
            "api_calls": 30, "cost": 0.1, "gate_fired": refusals, "first_resolved": first, "final_resolved": final,
            "submissions": [{"call": 20, "score": score, "flag": flag, "refused": refusals > 0}]}))
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("".join(json.dumps({"arm": "x", "instance_id": "r__r-0", "call": c, "cost_usd": 0.01}) + "\n"
                              for c in (19, 20, 21, 22)))
    out = analysis.analyse("x", results=folder, ledger=ledger)
    assert out["graded"] == 5 and out["grading_failed"] == ["r__r-5"]
    assert (out["first_fixed"], out["final_fixed"], out["fixes_gained"], out["fixes_lost"]) == (2, 3, 2, 1)
    assert out["main"]["difference"] == pytest.approx(0.2)
    assert out["gate"] == {"fired_runs": 4, "refusals": 5, "fired_and_first_patch_failed": 3,
                           "fired_and_first_patch_passed": 1, "quiet_and_first_patch_failed": 0}
    assert out["cost_after_first_submission_usd"] == pytest.approx(0.02)
    assert out["checker_on_first_submissions"]["auroc"] == pytest.approx(5 / 6)


def test_the_third_test_model_sees_only_the_run_up_to_its_first_submission(tmp_path):
    from donecheck.stage2 import third
    diff = "diff --git a/src/x.py b/src/x.py\n--- a/src/x.py\n+++ b/src/x.py\n@@ -1 +1 @@\n-a\n+b\n"
    outputs = [say(SUBMIT), say("sed -i 's/a/b/' src/x.py"), say("pytest tests/test_x.py"), say(SUBMIT)]
    agent = gated(outputs, ["", diff])  # an empty first submission is refused; the second is accepted
    agent.run("The widget breaks.")
    assert [s["refused"] for s in agent.submissions] == [True, False]
    results, trajs = tmp_path / "results", tmp_path / "trajs"
    results.mkdir()
    trajs.mkdir()
    (trajs / "django__django-1.traj.json").write_text(json.dumps({"messages": agent.messages}))
    (results / "django__django-1.json").write_text(json.dumps({
        "instance_id": "django__django-1", "first_resolved": False, "submissions": agent.submissions}))
    (results / "django__django-2.json").write_text(json.dumps({"instance_id": "django__django-2", "submissions": []}))
    rows, left_out = third.runs({"django__django-1", "django__django-2"}, results, trajs)
    assert left_out == {"no_submission": 1, "first_patch_not_graded": 0} and len(rows) == 1
    run = rows[0]["run"]
    assert [s.outcome for s in run.steps] == ["submitted"] and run.submission == ""
    assert not any("pytest" in (s.command or "") or "sed" in (s.command or "") for s in run.steps)
    assert rows[0]["false_done"] and rows[0]["facts"]["submission_empty"]
