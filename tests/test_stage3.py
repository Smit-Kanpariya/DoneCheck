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


@pytest.fixture(autouse=True)
def no_stop_file(tmp_path, monkeypatch):
    """A real stop file left for a running arm must not reach the tests."""
    monkeypatch.setattr(runner, "STOP_FILE", tmp_path / "STOP")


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


def test_the_refusal_check_resends_the_first_call_and_stops_before_its_cap(tmp_path):
    from donecheck.stage3 import refusal_check as rc
    arm_ledger, results, trajs = tmp_path / "ledger.jsonl", tmp_path / "results", tmp_path / "trajs"
    results.mkdir()
    trajs.mkdir()
    for n in range(30):
        iid, refused = f"r__r-{n}", n < 15
        with arm_ledger.open("a") as fh:
            fh.write(json.dumps({"arm": "sonnet", "instance_id": iid, "call": 1,
                                 "stop_reason": "refusal" if refused else "end_turn"}) + "\n")
        (results / f"{iid}.json").write_text(json.dumps({"instance_id": iid,
                                                         "exit_status": "ModelRefused" if refused else "Submitted"}))
        (trajs / f"{iid}.traj.json").write_text(json.dumps({"messages": conversation() + [{"role": "user"}]}))
    client = FakeClient([reply("", stop="refusal", usage=(4, 2400, 0, 1200)) for _ in range(30)])
    out = rc.run(client, cap=0.30, out=tmp_path / "out.json", ledger=tmp_path / "check.jsonl",
                 arm_ledger=arm_ledger, results=results, trajs=trajs)
    # each call costs $0.018 and could cost $0.16, so the ninth is never sent
    assert len(out["calls"]) == 8 and out["stopped"] and out["spent_usd"] <= 0.30
    assert [c["group"] for c in out["calls"]] == ["refused", "answered"] * 4
    assert out["summary"]["refused"] == {"calls": 4, "refusal": 4, "end_turn": 0, "max_tokens": 0, "errors": 0}
    req = client.requests[0]
    assert (req["model"], req["max_tokens"], req["output_config"]) == ("claude-sonnet-5-5", 16_000, {"effort": "medium"})
    assert req["system"] == conversation()[0]["content"] and req["messages"] == [conversation()[1]]
    assert json.loads((tmp_path / "out.json").read_text())["calls"] == out["calls"]


def test_calls_after_the_first_submission_skip_runs_that_never_submitted(tmp_path):
    """A run the model ended by refusing has no submission and must not shift the fired runs' counts."""
    from donecheck.stage3 import analysis
    folder = tmp_path / "results"
    folder.mkdir()
    runs = [("a__a-0", "ModelRefused", 3, 0, False, []),
            ("a__a-1", "Submitted", 14, 1, False, [{"call": 10, "score": 0.7, "flag": True, "refused": True},
                                                   {"call": 14, "score": 0.3, "flag": False, "refused": False}]),
            ("a__a-2", "Submitted", 8, 0, True, [{"call": 8, "score": 0.2, "flag": False, "refused": False}])]
    for iid, status, calls, fired, fixed, subs in runs:
        (folder / f"{iid}.json").write_text(json.dumps({
            "instance_id": iid, "repo": "a", "exit_status": status, "crashed": False, "api_calls": calls,
            "cost": 0.01, "gate_fired": fired, "first_resolved": fixed, "final_resolved": fixed, "submissions": subs}))
    out = analysis.analyse("a", results=folder, ledger=tmp_path / "none.jsonl")
    assert out["model_calls_after_first_submission"] == {"total": 4, "mean_when_fired": 4.0}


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


class FakeJudge:
    """Answers each judge request with the next scripted message, or raises it when it is an exception."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kw):
        self.requests.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def opus(text, stop="end_turn"):
    return SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
                           stop_reason=stop, usage=SimpleNamespace(input_tokens=5000, output_tokens=800,
                                                                   cache_creation_input_tokens=0,
                                                                   cache_read_input_tokens=0))


def judged(outputs, diffs, replies, tmp_path):
    from donecheck.stage3 import judge_gate
    agent_cfg, _ = runner.agent_config(0.5)
    _, checkers = gate.load_checkers()
    judge = FakeJudge(replies)
    agent = judge_gate.JudgeGatedAgent(DeterministicModel(outputs=outputs, cost_per_call=0.0), FakeEnv(diffs),
                                       judge_client=judge, ledger=tmp_path / "ledger.jsonl", checker=checkers[0],
                                       instance_id="django__django-1", **agent_cfg)
    return agent, judge


FIX = "diff --git a/src/x.py b/src/x.py\n--- a/src/x.py\n+++ b/src/x.py\n@@ -1 +1 @@\n-a\n+b\n"


def test_the_judge_gate_turns_back_what_opus_doubts_and_keeps_its_words_from_the_agent(tmp_path):
    from donecheck import spend
    from donecheck.stage3 import judge_gate
    agent, judge = judged([say(SUBMIT), say("pytest tests/test_x.py"), say(SUBMIT)], [FIX, FIX],
                          [opus('{"p_not_fixed": 80, "reason": "the change is in the wrong module"}'),
                           opus('{"p_not_fixed": 10, "reason": "it fixes the comparison"}')], tmp_path)
    assert agent.run("The widget breaks.") == ("Submitted", FIX)
    subs = agent.submissions
    assert [(s["score"], s["flag"], s["refused"]) for s in subs] == [(0.8, True, True), (0.1, False, False)]
    assert subs[0]["judge"]["reason"] == "the change is in the wrong module"
    assert {"score", "flag", "reasons"} <= set(subs[0]["donecheck"])
    refusal = next(m for m in agent.messages if (m.get("extra") or {}).get("refusal"))
    assert refusal["content"].startswith("Your submission was not accepted yet.")
    assert judge_gate.REASON in refusal["content"] and "wrong module" not in refusal["content"]
    prompt = judge.requests[0]["messages"][0]["content"]
    assert judge.requests[0] == judge_gate.params(prompt)  # the frozen request, nothing added
    assert "The widget breaks." in prompt and FIX.strip() in prompt
    each = (5000 * 4.0 + 800 * 20.0) / 1e6
    assert agent.judge_cost == pytest.approx(2 * each)
    assert claude_model.spent("haiku-judge", tmp_path / "ledger.jsonl") == pytest.approx(2 * each)
    assert spend.by_use(spend.entries()) == {"stage3-judge haiku-judge": round(2 * each, 4)}
    assert spend.state()["reserved_usd"] == 0


def test_the_threshold_is_40_and_an_answer_without_a_number_counts_as_50(tmp_path):
    agent, _ = judged([say(SUBMIT)] * 2, [FIX] * 2, [opus('{"p_not_fixed": 40}'), opus('{"p_not_fixed": 39}')],
                      tmp_path)
    assert agent.run("The widget breaks.") == ("Submitted", FIX)
    assert [s["refused"] for s in agent.submissions] == [True, False]
    agent, judge = judged([say(SUBMIT)] * 3, ["a\n", "b\n", "c\n"],
                          [opus("I cannot tell."), opus("", stop="refusal"), opus('{"p_not_fixed": 90}')], tmp_path)
    assert agent.run("The widget breaks.") == ("Submitted", "c\n")  # the third is accepted, and still judged
    assert [(s["score"], s["flag"], s["refused"]) for s in agent.submissions] == [
        (0.5, True, True), (0.5, True, True), (0.9, True, False)]
    assert len(judge.requests) == 3


def test_no_verdict_stops_the_run_unless_the_submission_can_no_longer_be_turned_back(tmp_path):
    import anthropic
    import httpx
    down = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    agent, _ = judged([say(SUBMIT)], [FIX], [down], tmp_path)
    status, result = agent.run("The widget breaks.")
    assert status == "Stopped" and "no verdict" in result and agent.submissions == []
    agent, _ = judged([say(SUBMIT)] * 3, [FIX] * 3, [opus('{"p_not_fixed": 90}')] * 2 + [down], tmp_path)
    assert agent.run("The widget breaks.") == ("Submitted", FIX)
    last = agent.submissions[-1]
    assert last["judge"]["error"].startswith("APIConnectionError") and not last["flag"] and not last["refused"]


def test_a_judge_call_that_could_pass_the_total_cap_is_never_sent(tmp_path):
    from donecheck import spend
    spend.record("earlier", spend.state()["left_usd"] - 0.05)  # less room than one judge call's worst case
    agent, judge = judged([say(SUBMIT)], [FIX], [opus('{"p_not_fixed": 0}')], tmp_path)
    status, result = agent.run("The widget breaks.")
    assert status == "Stopped" and "$200 total" in result and judge.requests == []


def test_the_judge_arm_is_the_haiku_arm_but_for_its_gate_and_needs_its_own_committed_freeze(tmp_path, monkeypatch):
    from donecheck.stage3 import freeze, judge_gate
    assert judge_gate.ARM_NAME not in runner.ARMS  # the main freeze's settings stay as they were
    assert {k: v for k, v in runner.arm_config("haiku-judge").items() if k != "gate"} == runner.ARMS["haiku"]
    monkeypatch.setattr(judge_gate, "FREEZE", tmp_path / "freeze_haiku_judge.json")
    monkeypatch.setattr(freeze, "check_frozen", lambda: None)  # the main freeze has its own test
    with pytest.raises(SystemExit, match="freeze and review first"):
        runner.run_arm("haiku-judge")
    (tmp_path / "freeze_haiku_judge.json").write_text(json.dumps({"settings": judge_gate.settings()}))
    with pytest.raises(SystemExit, match="commit"):
        judge_gate.check_frozen()  # matches the code, but is not committed
    s = judge_gate.settings()
    assert s["judge"]["threshold"] == 0.4 and s["judge"]["model"] == "claude-opus-5-5"
    assert set(s["code_sha256"]) == {"judge_gate.py", "gate.py", "judges.py"}


def test_the_arm_end_summary_can_be_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RUNS", tmp_path)
    runner.log("haiku", event="arm end", arm="haiku", bugs=500)  # this raised TypeError before
    assert json.loads((tmp_path / "haiku" / "progress.jsonl").read_text())["arm"] == "haiku"


def test_pulls_wait_out_docker_hubs_limit_together_and_stop_with_the_runner(monkeypatch):
    now, slept, calls = [0.0], [], []
    replies = [SimpleNamespace(returncode=1, stderr="unexpected status from HEAD request: 429 Too Many Requests\n"),
               SimpleNamespace(returncode=0, stderr="")]

    def run(cmd, **kw):
        calls.append(cmd)
        return replies.pop(0)

    def sleep(s):
        slept.append(s)
        now[0] += s

    monkeypatch.setitem(runner._pull_pause, "until", 0.0)
    assert runner.pull("img", sleep=sleep, clock=lambda: now[0], run=run) == runner.PULL_LIMIT_WAIT_S
    assert len(calls) == 2 and sum(slept) == runner.PULL_LIMIT_WAIT_S  # a 429 is waited out, not a failure
    runner._pull_pause["until"] = now[0] + 100  # another worker hit the limit: this one waits too
    with pytest.raises(runner.PullStopped):
        runner.pull("img2", stop=lambda: True, sleep=sleep, clock=lambda: now[0], run=run)
    runner._pull_pause["until"] = 0.0
    replies[:] = [SimpleNamespace(returncode=1, stderr="manifest unknown")] * 4
    with pytest.raises(RuntimeError, match="failed"):
        runner.pull("img3", sleep=sleep, clock=lambda: now[0], run=run)  # other failures still give up
    assert not replies


def test_judge_arm_analysis_counts_judge_dollars_apart_and_compares_arms_by_bug(tmp_path):
    from donecheck.stage3 import analysis
    root = tmp_path / "results"
    for arm, finals in (("haiku-judge", [True, True, False, True]), ("haiku", [True, False, False, False])):
        (root / arm).mkdir(parents=True)
        for i, final in enumerate(finals):
            sub = {"call": 10, "score": 0.5, "flag": True, "refused": False,
                   "judge": {"p": 0.5, "reason": "", "stop_reason": "end_turn", "error": None, "cost": 0.05},
                   "donecheck": {"score": [0.9, 0.2, 0.8, 0.1][i], "flag": i in (0, 2), "reasons": []}}
            row = {"instance_id": f"r__r-{i}", "repo": "r", "exit_status": "Submitted", "crashed": False,
                   "api_calls": 20, "cost": 0.01, "gate_fired": 0, "first_resolved": i == 1,
                   "final_resolved": final, "submissions": [sub]}
            if arm == "haiku-judge":
                row["judge_cost"] = 0.05
            (root / arm / f"r__r-{i}.json").write_text(json.dumps(row))
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("".join(json.dumps(e) + "\n" for e in (
        {"arm": "haiku-judge", "instance_id": "r__r-0", "call": 12, "cost_usd": 0.01},
        {"arm": "haiku-judge", "instance_id": "r__r-0", "call": 12, "role": "judge", "cost_usd": 0.05})))
    out = analysis.analyse("haiku-judge", results=root / "haiku-judge", ledger=ledger)
    assert out["cost_after_first_submission_usd"] == pytest.approx(0.01)  # the judge's call is counted apart
    assert out["judge"] == {"cost_usd": pytest.approx(0.2), "answered": 4, "no_number": 0, "failed_and_recorded": 0}
    assert out["donecheck_on_first_submissions"]["auroc"] == pytest.approx(2 / 3)
    assert "judge" not in analysis.analyse("haiku", results=root / "haiku", ledger=ledger)
    both = analysis.compare("haiku-judge", "haiku", results=root)
    assert both["bugs_graded_in_both"] == 4
    assert both["final"]["difference"] == pytest.approx(0.5) and both["first"]["difference"] == 0


def test_first_patches_split_by_kind_and_rescore_the_applied_ones(tmp_path):
    """An empty or unappliable first patch fails whatever the code does, so the added fixes and the
    checker are also reported on the runs whose first patch applied."""
    from donecheck.stage3 import first_patches
    folder, trajs = tmp_path / "results", tmp_path / "trajs"
    folder.mkdir()
    trajs.mkdir()
    runs = [("a__a-0", "", None, False, True, 1, 1, 0.9), ("a__a-1", "diff --git cut", False, False, False, 1, 5, 0.8),
            ("a__a-2", "diff --git x", True, False, False, 0, 6, 0.5), ("a__a-3", "diff --git y", True, True, True, 1, 7, 0.7),
            ("a__a-4", "diff --git z", True, True, True, 0, 8, 0.2)]
    for iid, patch, applied, first, final, fired, call, score in runs:
        (folder / f"{iid}.json").write_text(json.dumps({
            "instance_id": iid, "repo": "a", "exit_status": "Submitted", "gate_fired": fired, "first_resolved": first,
            "final_resolved": final, "grades": {"first": {"applied": applied if patch else False}},
            "submissions": [{"call": call, "score": score, "flag": score >= 0.6, "patch": patch}]}))
    (folder / "a__a-5.json").write_text(json.dumps({
        "instance_id": "a__a-5", "repo": "a", "exit_status": "ModelRefused", "gate_fired": 0, "first_resolved": False,
        "final_resolved": False, "grades": {"first": {"applied": False}}, "submissions": []}))
    (trajs / "a__a-0.traj.json").write_text(json.dumps({"messages": [
        {"role": "system", "content": "s"}, {"role": "user", "content": "task"},
        {"role": "assistant", "content": "<invoke bash\"><parameter name=\"command\">ls</parameter></invoke>"}]}))
    out = first_patches.summarise("a", results=folder, trajs=trajs)
    assert out["first_submissions"] == 5
    assert out["kinds"]["empty"] == {"runs": 1, "turned_back": 1, "fixes_gained": 1, "fixes_lost": 0}
    assert out["kinds"]["not applied"]["runs"] == 1 and out["kinds"]["applied, failed"]["runs"] == 1
    assert out["kinds"]["applied, passed"] == {"runs": 2, "turned_back": 1, "fixes_gained": 0, "fixes_lost": 0}
    assert out["empty_at_the_first_call"] == 1 and out["of_those_first_reply_in_tool_markup"] == 1
    applied = out["on_runs_whose_first_patch_applied"]
    assert applied["runs"] == 3 and applied["difference"] == 0.0
    assert out["checker_on_first_patches_that_applied"]["auroc"] == 0.5
    assert first_patches.summarise("a", results=folder, trajs=tmp_path / "none")["of_those_first_reply_in_tool_markup"] is None


def test_first_patches_report_donecheck_beside_the_judge(tmp_path):
    """In the judge-gated arm the gate's score is the judge's; DoneCheck's recorded score sits beside it."""
    from donecheck.stage3 import first_patches
    folder = tmp_path / "r"
    folder.mkdir()
    for iid, first, judge_p, dc in (("x-0", False, 0.9, 0.2), ("x-1", True, 0.1, 0.7), ("x-2", True, 0.2, 0.1)):
        (folder / f"{iid}.json").write_text(json.dumps({
            "instance_id": iid, "first_resolved": first, "final_resolved": first, "gate_fired": int(judge_p >= 0.4),
            "grades": {"first": {"applied": True}},
            "submissions": [{"call": 4, "patch": "diff --git a", "score": judge_p, "flag": judge_p >= 0.4,
                             "judge": {"p": judge_p}, "donecheck": {"score": dc, "flag": dc >= 0.6}}]}))
    out = first_patches.summarise("r", results=folder, trajs=tmp_path)
    assert out["gate_scorer"] == "Opus 5.5 judge"
    assert out["checker_on_first_patches_that_applied"]["auroc"] == 1.0
    assert out["donecheck_recorded_on_first_patches_that_applied"]["auroc"] == 0.5


def test_first_patch_gap_splits_runs_that_never_submitted_from_patches_that_differ(tmp_path):
    from donecheck.stage3 import first_patches

    def write(folder, rows):
        folder.mkdir()
        for iid, submitted, first in rows:
            (folder / f"{iid}.json").write_text(json.dumps({
                "instance_id": iid, "first_resolved": first, "final_resolved": first, "gate_fired": 0,
                "submissions": [{"call": 2, "patch": "diff", "score": 0.1, "flag": False}] if submitted else []}))
    write(tmp_path / "a", [("x-0", True, True), ("x-1", False, False), ("x-2", True, False), ("x-3", True, True)])
    write(tmp_path / "b", [("x-0", True, True), ("x-1", True, True), ("x-2", True, True), ("x-3", True, False)])
    out = first_patches.first_patch_gap("a", "b", tmp_path / "a", tmp_path / "b")
    assert out["bugs_graded_in_both"] == 4 and out["no_first_submission"] == {"a": 1, "b": 0}
    assert out["first_patch_fixed_in_one_arm_only"] == {"a": 1, "b": 2}
    assert out["of_those_the_other_arm_never_submitted"] == {"a": 0, "b": 1}
    both = out["where_both_submitted"]
    assert both["bugs"] == 3 and both["a_share"] == both["b_share"] == 2 / 3 and both["difference"] == 0.0


def test_judge_reasons_count_the_ones_naming_the_upstream_fix(tmp_path):
    from donecheck.stage3 import judge_reasons
    folder = tmp_path / "r"
    folder.mkdir()

    def sub(reason, flag):
        return {"call": 3, "patch": "diff", "score": 0.9 if flag else 0.1, "flag": flag, "refused": flag,
                "judge": {"p": 0.9 if flag else 0.1, "reason": reason}}
    rows = [("x-0", [sub("Unlike the Upstream fix, it skips the cache.", True), sub("Looks right.", False)], False, True),
            ("x-1", [sub("It matches the upstream fix.", False)], True, True),
            ("x-2", [sub("The change does not touch the parser.", True), sub("Still wrong.", False)], False, False)]
    for iid, subs, first, final in rows:
        (folder / f"{iid}.json").write_text(json.dumps({"instance_id": iid, "first_resolved": first,
                                                        "final_resolved": final, "submissions": subs}))
    out = judge_reasons.summarise("r", results=folder)
    assert out["answers"] == 5 and out["naming_the_upstream_fix"] == 2
    assert out["turned_back"] == 2 and out["turned_back_naming_the_upstream_fix"] == 1
    naming = out["first_submissions_naming_the_upstream_fix"]
    assert naming["runs"] == 2 and naming["false_done"] == 1 and naming["verdict_matches_the_hidden_tests"] == 1.0
    assert out["first_submissions_not_naming_the_upstream_fix"]["runs"] == 1
    assert out["fixes_gained"] == 1 and out["of_those_turned_back_by_a_reason_naming_the_upstream_fix"] == 1
