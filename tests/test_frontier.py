"""The frontier judge without network or key: request shape, budget refusals, collection and scoring."""

import json
from types import SimpleNamespace

import pytest

from donecheck import frontier, judges, judging


def message(text, stop="end_turn", tokens_in=1000, tokens_out=300):
    return SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
                           stop_reason=stop, usage=SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out,
                                                                   cache_creation_input_tokens=0,
                                                                   cache_read_input_tokens=0))


class FakeAPI:
    def __init__(self):
        self.created, self.batches = [], {}
        self.messages = SimpleNamespace(create=self.create, batches=SimpleNamespace(
            create=self.batch_create, retrieve=self.retrieve, results=self.results))

    def create(self, **kw):
        self.created.append(kw)
        return message('{"p_not_fixed": 70, "reason": "x"}')

    def batch_create(self, requests):
        self.batches["b1"] = requests
        return SimpleNamespace(id="b1")

    def retrieve(self, batch_id):
        return SimpleNamespace(processing_status="ended", request_counts=SimpleNamespace(processing=0))

    def results(self, batch_id):
        for i, r in enumerate(self.batches[batch_id]):
            if i == 0:
                yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(type="errored"))
            elif i == 1:
                yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(
                    type="succeeded", message=message("", stop="refusal")))
            else:
                yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(
                    type="succeeded", message=message('{"p_not_fixed": 20, "reason": "y"}')))


@pytest.fixture
def judge_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(judging, "JUDGE_DIR", tmp_path / "eval/judges")
    monkeypatch.setattr(frontier, "DIR", tmp_path / "eval/judges/opus")
    monkeypatch.setattr(frontier, "FREEZE", tmp_path / "eval/judge_freeze_opus.json")
    for split, n in (("building", 6), ("final", 4)):
        d = tmp_path / "eval/judges" / split
        d.mkdir(parents=True)
        for judge in judges.JUDGES:
            with (d / f"prompts_{judge}.jsonl").open("w") as fh:
                for i in range(n):
                    fh.write(json.dumps({"model": "m", "instance_id": f"b__b-{i}", "judge": judge,
                                         "prompt_version": judges.PROMPT_VERSION, "prompt": "x" * 3000}) + "\n")
    return tmp_path


def test_requests_carry_no_sampling_parameters():
    p = frontier.params("hello")
    assert p["model"] == "claude-opus-5-5" and p["output_config"] == {"effort": "medium"}
    assert not {"temperature", "top_p", "top_k", "fallbacks", "thinking"} & set(p)


def test_pilot_then_estimate_then_batch_then_collect(judge_dir):
    api = FakeAPI()
    out = frontier.pilot(n_per_judge=2, api=api)
    assert out["sent"] == 4 and len(api.created) == 4
    est = frontier.estimate("building")
    assert est["requests"] == 8 and est["output_tokens_per_answer"] == 300
    assert est["expected_usd"] == pytest.approx((1000 / 3000 * 3000 * 8 * 2.0 + 8 * 300 * 10.0) / 1e6)
    with pytest.raises(SystemExit, match="freeze"):
        frontier.submit("final", api=api)
    record = frontier.submit("building", api=api)
    assert record["requests"] == 8 and len(api.batches["b1"]) == 8
    with pytest.raises(SystemExit, match="not collected"):
        frontier.submit("building", api=api)
    got = frontier.collect("building", api=api)
    assert got["answers"] == 7 and got["not_answered"] == 1
    answers = judges.read_answers(frontier.answers_path("notes", "building"))
    refused = [a for a in answers.values() if a["stop_reason"] == "refusal"]
    assert len(refused) == 1 and refused[0]["p"] is None  # counts as no answer, scored 50
    assert all(a["judge_model"] == "claude-opus-5-5" for a in answers.values())


def test_the_total_cap_splits_a_batch_and_refuses_a_pilot_call(judge_dir):
    from donecheck import spend
    api = FakeAPI()
    frontier.pilot(n_per_judge=1, api=api)
    assert spend.by_use(spend.entries()) == {"judge pilot": round(2 * (1000 * 4.0 + 300 * 20.0) / 1e6, 4)}
    each = frontier.worst_request("x" * 3000, "batch")
    assert each == pytest.approx((3100 * 2.0 + 16_000 * 10.0) / 1e6)
    spend.record("earlier", spend.state()["left_usd"] - 3.5 * each)  # room for three requests at their worst
    first = frontier.submit("building", api=api)
    assert first["requests"] == 3 and first["left_for_a_later_batch"] == 7
    assert spend.state()["reserved_usd"] == pytest.approx(3 * each)
    got = frontier.collect("building", api=api)
    assert got["answers"] == 2 and got["not_answered"] == 1 and got["unanswered"] == 8
    assert spend.state()["reserved_usd"] == 0  # the real costs were recorded and the reservation ended
    second = frontier.submit("building", api=api)
    assert second["requests"] == 3 and [f.name for f in frontier.batch_files("building")] == [
        "batch_building_1.json", "batch_building_2.json"]
    created = len(api.created)
    with pytest.raises(spend.OverBudget):
        frontier.pilot(n_per_judge=1, api=api)
    assert len(api.created) == created  # refused before anything was sent


def test_budget_and_ask_limits_refuse(judge_dir, monkeypatch):
    api = FakeAPI()
    frontier.pilot(n_per_judge=1, api=api)
    monkeypatch.setattr(frontier, "ASK_ABOVE_USD", {"building": 0.0001})
    with pytest.raises(SystemExit, match="ask first"):
        frontier.submit("building", api=api)
    monkeypatch.setattr(frontier, "BUDGET_USD", 0.0001)
    with pytest.raises(SystemExit, match="budget"):
        frontier.submit("building", api=api, approved_usd=1.0)


def test_upstream_counts_the_answers_that_name_the_real_fix(tmp_path):
    rows = [{"model": "m", "instance_id": "a__a-1", "answer": '{"p_not_fixed": 5, "reason": "Matches the Upstream fix."}'},
            {"model": "m", "instance_id": "a__a-2", "answer": '{"p_not_fixed": 90, "reason": "The loop still skips 0."}'}]
    (tmp_path / "answers_task_diff_final.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = frontier.upstream(answers_dir=tmp_path, out=tmp_path / "upstream.json")
    assert out["answers"] == {"task_diff, final": {"answers": 2, "naming_the_upstream_fix": 1}}
    assert json.loads((tmp_path / "upstream.json").read_text())["not_part_of_the_frozen_protocol"] is True
