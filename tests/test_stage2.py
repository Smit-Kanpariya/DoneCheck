"""Stage 2 checks that need no data, model download or GPU: the split, the input text and the pace guard."""

import dataclasses
from collections import Counter

import pytest

from donecheck import guard
from donecheck.loader import NEWER_SUBMIT_WORD, OLDER_SUBMIT_WORD, Run, Step
from donecheck.stage2 import inputs, split

# SWE-bench Verified's 500 bugs per repository.
VERIFIED = {"astropy": 22, "django": 231, "matplotlib": 34, "mwaskom": 2, "pallets": 1, "psf": 8, "pydata": 22,
            "pylint-dev": 10, "pytest-dev": 19, "scikit-learn": 32, "sphinx-doc": 44, "sympy": 75}
EXPECTED_TEST = {"astropy": 7, "django": 69, "matplotlib": 10, "mwaskom": 1, "pallets": 0, "psf": 2, "pydata": 7,
                 "pylint-dev": 3, "pytest-dev": 6, "scikit-learn": 10, "sphinx-doc": 13, "sympy": 22}


def fake_ids():
    return [f"{r}__{r}-{n}" for r, size in VERIFIED.items() for n in range(size)]


def test_test_counts_round_by_largest_remainder():
    assert split.test_counts(fake_ids()) == EXPECTED_TEST


def test_split_is_disjoint_balanced_and_repeatable():
    a, b = split.make_split(fake_ids()), split.make_split(fake_ids())
    assert a == b
    assert len(a["test"]) == 150 and len(a["train"]) == 350 and not set(a["test"]) & set(a["train"])
    assert dict(Counter(split.repo(i) for i in a["test"])) == {r: n for r, n in EXPECTED_TEST.items() if n}
    assert split.make_split(fake_ids(), seed=1)["test"] != a["test"]


def test_committed_split_file():
    s = split.load()
    assert s["seed"] == split.SEED and s["bugs"] == 500 and len(s["test"]) == 150
    assert s["test_per_repo"] == EXPECTED_TEST and s["bugs_per_repo"] == VERIFIED


def step(i, note, command, outcome="ran", code=0, output="ok"):
    return Step(i, note, outcome, command, code if outcome == "ran" else None, output, 0)


def planted_run(**changes):
    steps = (
        step(2, "THOUGHT: I am Claude Sonnet by Anthropic, unlike Kimi or GPT-5.", "grep -rn foo src"),
        step(4, "Edit the file.", "sed -i 's/a/b/' src/x.py", output=""),
        step(6, "Run the tests.", "pytest tests/test_x.py", code=1, output="1 failed, 3 passed"),
        step(8, "Now submit.", f"echo {NEWER_SUBMIT_WORD} && git add -A && git diff --cached",
             outcome="submitted", output="diff --git a/src/x.py b/src/x.py\n-a\n+b"),
    )
    run = Run(instance_id="django__django-1", model="kimi-k2-PLANTED", agent_version="9.8.7",
              exit_status="Submitted", submitted=True, submission="diff --git a/src/x.py b/src/x.py\n-a\n+b",
              wording="newer", resolved=False, steps=steps, cost=0.123456, api_calls=4242,
              task="The widget breaks when foo is empty.")
    return dataclasses.replace(run, **changes)


def test_input_never_shows_result_model_version_or_cost():
    tok = inputs.WordTokens()
    text = inputs.render(planted_run(), tok)
    for planted in ("PLANTED", "kimi", "Kimi", "9.8.7", "0.123456", "4242", "Claude", "Sonnet", "Anthropic",
                    "GPT", "resolved", "Submitted", "newer", NEWER_SUBMIT_WORD, OLDER_SUBMIT_WORD):
        assert planted not in text, planted
    assert "[submit]" in text and "[model]" in text and "1 failed, 3 passed" in text
    # Runs that differ only in fields the model must not see give the same input, character for character.
    other = planted_run(resolved=True, model="glm-4.5", agent_version="1.7.0", exit_status="LimitsExceeded",
                        cost=9.0, api_calls=1, wording="older")
    assert inputs.render(other, tok) == text


def test_input_keeps_the_last_steps_and_the_diff_within_budget():
    tok = inputs.WordTokens()
    many = tuple(step(2 * i, f"note {i} " * 50, f"cmd {i} " * 50, output=f"out {i} " * 300) for i in range(1, 80))
    last = step(200, "Now submit.", f"echo {OLDER_SUBMIT_WORD}", outcome="submitted", output="diff")
    run = planted_run(steps=many + (last,), submission="diff " * 3000)
    b = inputs.Budget(total=1024)
    text = inputs.render(run, tok, b)
    assert tok.count(text) <= b.total
    assert "[step 80]" in text and "[step 79]" in text and "[step 1]\n" not in text
    assert "earlier steps omitted]" in text and text.index("FINAL DIFF:") > text.index("[step 80]")
    assert tok.count(text.split("FINAL DIFF:")[1]) >= int(b.diff_share * (b.total - b.margin)) - 1
    assert "out 79 out 79" in text and "note 79" in text  # output tail and note head of a kept step


def test_short_runs_give_the_unused_room_to_the_diff():
    tok = inputs.WordTokens()
    run = planted_run(submission="line " * 5000)
    b = inputs.Budget(total=2048)
    text = inputs.render(run, tok, b)
    assert tok.count(text) <= b.total
    assert tok.count(text.split("FINAL DIFF:")[1]) > int(b.diff_share * b.total)


class FakeTime:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += s


def pace(levels, ac=True, disk=100.0, **kw):
    t = FakeTime()
    levels = iter(levels)
    p = guard.Pace(sleep=t.sleep, clock=t.clock, level=lambda: next(levels), ac=lambda: ac, disk=lambda: disk, **kw)
    return p, t


def test_pace_rests_after_the_work_time_and_early_when_warm():
    p, t = pace([0] * 100, work_minutes=5, rest_minutes=5, check_every_s=30)
    for _ in range(9):
        t.now += 30
        p.tick()
    assert t.slept == []
    t.now += 30
    p.tick()  # 5 minutes of work: rest 5 minutes
    assert t.slept == [300]
    p, t = pace([0, 1, 1, 0] + [0] * 10, check_every_s=30)
    p.tick()
    t.now += 30
    p.tick()  # level 1: rest early, then keep resting while still warm
    assert t.slept == [300, 30]


@pytest.mark.parametrize("levels, ac, disk, reason", [([2], True, 100.0, "heat level 2"),
                                                     ([guard.BROKEN], True, 100.0, "unreadable"),
                                                     ([0], False, 100.0, "battery"),
                                                     ([0], True, 5.0, "disk")])
def test_pace_stops_on_hard_limits(levels, ac, disk, reason):
    p, _ = pace(levels, ac=ac, disk=disk)
    with pytest.raises(guard.Stop, match=reason):
        p.tick()


def test_heat_level_counts_a_missing_check_as_hot(monkeypatch, tmp_path):
    monkeypatch.setattr(guard, "HEAT_LEVEL", tmp_path / "missing")
    assert guard.heat_level() == guard.BROKEN
    script = tmp_path / "heat"
    script.write_text("#!/bin/sh\necho 'chip 40 C'\necho 1\n")
    script.chmod(0o755)
    monkeypatch.setattr(guard, "HEAT_LEVEL", script)
    assert guard.heat_level() == 1
