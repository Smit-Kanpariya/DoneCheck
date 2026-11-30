"""The Stage 2 protocol's order of steps: each step refuses until the one before it is done, and the
protocol cannot be frozen after a cross-validation or test result exists."""

import json

import pytest

from donecheck.stage2 import protocol


@pytest.fixture
def stage2(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "eval/stage2").mkdir(parents=True)
    (tmp_path / "eval/stage2/timing.json").write_text(json.dumps({"choice": {"length": 2048, "epochs": 1,
                                                                             "micro_batch": 1}}))
    return tmp_path


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_the_protocol_is_frozen_before_any_result(stage2):
    (stage2 / "eval/stage2/bert_cv_2048_1").mkdir()
    (stage2 / "eval/stage2/bert_cv_2048_1/fold0.json").write_text("{}")
    with pytest.raises(SystemExit, match="fold has finished"):
        protocol.freeze_protocol()
    (stage2 / "data_test").mkdir()
    with pytest.raises(SystemExit, match="data_test/ exists"):
        protocol.freeze_protocol()


def test_gate_waits_for_six_folds_then_compares_with_the_refit(stage2):
    with pytest.raises(SystemExit, match="freeze the protocol first"):
        protocol.gate()
    write(stage2 / "eval/stage2/protocol.json", {"candidate": {"length": 2048, "epochs": 1},
                                                 "gate": {"rule": protocol.GATE_RULE}})
    summary = {"folds_done": 5, "pooled_auroc": 0.70, "per_fold": [{"test_runs": 70}] * 5,
               "vs_refit": {"their_pooled_auroc": 0.72, "difference": -0.02, "difference_95": [-0.06, 0.02]}}
    write(stage2 / "eval/stage2/bert_cv_2048_1.json", summary)
    with pytest.raises(SystemExit, match="5 of 6 folds"):
        protocol.gate()
    summary |= {"folds_done": 6, "per_fold": [{"test_runs": 70}] * 6}
    write(stage2 / "eval/stage2/bert_cv_2048_1.json", summary)
    assert protocol.gate()["passed"] is False and protocol.gate()["held_out_runs"] == 420
    with pytest.raises(SystemExit, match="the gate failed"):
        protocol.freeze_model()
    summary["vs_refit"] |= {"difference": 0.01}
    write(stage2 / "eval/stage2/bert_cv_2048_1.json", summary)
    assert protocol.gate()["passed"] is True  # the point estimate decides; the test applies the strict rule


def test_no_download_before_a_committed_model_freeze_and_one_test_only(stage2):
    write(stage2 / "eval/stage2/model_freeze.json", {"frozen_at": "x"})
    with pytest.raises(SystemExit, match="before any test run is downloaded"):
        protocol.fetch_test()  # not committed: this folder is not even a git repository
    write(stage2 / "eval/stage2/test_results.json", {})
    with pytest.raises(SystemExit, match="the test runs once"):
        protocol.test()
