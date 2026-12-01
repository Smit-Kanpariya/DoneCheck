# DoneCheck Stage 3: an agent that has to show its evidence

Stage 3 puts the checker inside the agent's loop. A Claude agent works on each of the 500 SWE-bench
Verified bugs, and every time it submits, a gate scores the run so far with Stage 1's recipe. A
flagged submission is turned back with a fixed message, at most twice per run, and the agent keeps
working. The main result is the share of bugs fixed by the final patch minus the share fixed by the
first patch. Both patches come from the same run, so the difference is what the gate's refusals
changed.

- Haiku 5.5 (high effort), 500 bugs: the gate changed nothing. The first and the final patch fixed
  the same 378 bugs (75.6%), with 0 fixes gained and 0 lost. On Haiku's first submissions the
  checker's AUROC was 0.473, no better than chance.
- Sonnet 5.5 (medium effort), 497 graded bugs: the gate added 12 fixes and lost none, from 65.6% to
  68.0%, a gain of 2.4 points (95% interval 1.2 to 3.8). The checker's AUROC on Sonnet's first
  submissions was 0.658. The extra calls cost $1.38, about $0.11 per added fix.
- All 12 of those fixes started from a first submission that could not pass whatever the code did:
  11 were empty and 1 was a diff the agent had cut short itself. On the 391 Sonnet runs whose first
  patch applied, the gate added nothing, and the checker's AUROC on those patches was 0.562. A rule
  that only turns back empty or unappliable patches would have turned back the same 12 submissions.
  This breakdown was made after the results were in (section 3).
- Haiku 5.5 gated by the Opus 5.5 judge instead of the checker, 500 bugs: the gate added 17 fixes and
  lost none, from 71.4% to 74.8%, a gain of 3.4 points (2.0 to 5.0). Sixteen of the 17 started from a
  first patch that applied and failed, a kind DoneCheck's gate never turned into a fix. On the same
  first submissions the judge's AUROC was 0.933 and DoneCheck's 0.481. The judge cost $12.64 of the
  arm's $15.18.
- Two findings limit that result (section 8). The judge's one-sentence reason named "the upstream
  fix" in 411 of its 591 answers, though its prompt shows only the bug report and the change, and on
  one bug it wrote out a hidden test's expected message word for word. It was often recalling the
  public fix. And the same agent's first patches fixed 4.2 points fewer bugs in this arm than in the
  Haiku arm (95% interval 1.4 to 7.2), so this arm's final share ended no higher than the Haiku arm's
  75.6%.

Every number below comes from a file in `eval/stage3/`, named in each section.

## 1. Setup (`freeze.json`, `runner.py`, `gate.py`)

- The agent is mini-SWE-agent 1.17.2 with a 250-step limit. Each bug runs in a Docker container from
  its published SWE-bench image (x86_64, through Colima and Rosetta on this Mac). The first and the
  final submitted patch are graded on the hidden tests by the SWE-bench harness (swebench 5.0.2),
  with a 30-minute timeout and two attempts.
- The models get adaptive thinking, automatic prompt caching and up to 64,000 output tokens, with no
  sampling parameters sent.

  | Arm | Model | Effort | Cap per run | Cap per arm |
  |---|---|---|---|---|
  | haiku | claude-haiku-5-5 | high | $0.50 | $60 |
  | sonnet | claude-sonnet-5-5 | medium | $1.50 | $75 |

- All 500 bugs run in one seeded order (seed 20261129). Every paid call is checked against one shared
  ledger with a $200 total for the project.
- The gate never sees the hidden tests or the correct fix. At each submission the run so far goes
  through Stage 1's loader and checks, and the bug's fold checker scores it. The 500 bugs are split
  into 5 folds of 100, seeded and balanced by repository. Each fold's checker is Stage 1's recipe (25
  facts, logistic regression) refit on the six Stage 1 models' runs of the other 400 bugs, about
  2,330 runs. Its threshold is the lowest score that flags at most 15% of fixed runs in
  leave-one-model-out cross-validation on those runs. The five thresholds fell between 0.620 and
  0.640, and they caught 38% to 43% of false "done" runs in that cross-validation
  (`checkers/summary.json`).
- At or above the threshold, the submission is turned back with this message and up to three plain
  reasons from the checks; the third submission is always accepted:

  > Your submission was not accepted yet. An automatic review of your work so far found too little
  > evidence that the fix works: {reasons} Check your work: reproduce the problem, then run the
  > relevant existing tests or your own script after your last edit, and fix anything that fails.
  > Then submit again with the same command. The review can turn a submission back at most {limit}
  > times; this was time {number}.

- The freeze was written at 00:55:39 AST on 30 November 2026 (code at commit 004c4f9, committed in
  d54c036), after a gold check and a pilot. It fixes the main result, the reports listed below and
  the Sonnet arm's changes from the Haiku arm.
- Gold check (`gold_check.json`): on 12 SWE-bench Lite bugs, the official fix passed on 11 and the
  unfixed code failed on all 12. The exception, psf__requests-863, is a 2012 bug whose tests call the
  live httpbin.org service. Each Verified bug also gets a gold grade, and the official fix fails on
  this Mac for 5 of them (django__django-10097 and four psf__requests bugs). The main result is
  repeated without those bugs.
- Pilot: 10 Lite bugs cost $0.033, the gate never fired and 7 bugs were fixed.

## 2. Main result (`results_haiku.json`, `results_sonnet.json`)

| Arm | Bugs graded | Fixed by first patch | Fixed by final patch | Difference, points (95% interval) | Gained | Lost |
|---|---|---|---|---|---|---|
| Haiku 5.5 | 500 | 378 (75.6%) | 378 (75.6%) | 0.0 (0.0 to 0.0) | 0 | 0 |
| Sonnet 5.5 | 497 | 326 (65.6%) | 338 (68.0%) | 2.4 (1.2 to 3.8) | 12 | 0 |

- The intervals come from 2,000 paired resamples of whole bugs (seed 20261117). By the frozen rule
  the gate helped if the interval is above 0: it did for Sonnet and did not for Haiku.
- On the bugs whose official fix passes here, Haiku stays at 76.4% on 495 bugs, and Sonnet goes from
  66.3% to 68.7% on 492 bugs, a gain of 2.4 points (1.2 to 3.9).
- All 500 bugs ran in both arms. Three Sonnet runs have no grade (section 7).

## 3. When the gate fired (`results_*.json`, `gate`)

| Arm | Runs turned back | Refusals | First patch had failed | First patch had passed | Not turned back, first patch failed |
|---|---|---|---|---|---|
| Haiku 5.5 | 22 | 33 | 7 | 15 | 115 |
| Sonnet 5.5 | 52 | 65 | 25 | 27 | 146 |

- In the Sonnet arm, 12 of the 25 runs turned back on a failing patch ended with a fix, and none of
  the 27 turned back on a passing patch lost it.
- In the Haiku arm, none of the 7 runs turned back on a failing patch ended with a fix.
- Most false "done" claims went through unchallenged: 115 in the Haiku arm and 146 in the Sonnet arm.

### Where the 12 fixes came from (exploratory, `first_patches.json`)

This breakdown is not part of the frozen protocol; it was made after reading the Sonnet runs that
gained a fix. Each run's first submitted patch falls into one of four kinds, from its grading record:

| Arm | Kind of first patch | Runs | Turned back | Fixes gained | Fixes lost |
|---|---|---|---|---|---|
| Haiku 5.5 | empty | 5 | 5 | 0 | 0 |
| Haiku 5.5 | not applied | 0 | 0 | 0 | 0 |
| Haiku 5.5 | applied, hidden tests failed | 92 | 2 | 0 | 0 |
| Haiku 5.5 | applied, hidden tests passed | 378 | 15 | 0 | 0 |
| Sonnet 5.5 | empty | 17 | 17 | 11 | 0 |
| Sonnet 5.5 | not applied | 2 | 1 | 1 | 0 |
| Sonnet 5.5 | applied, hidden tests failed | 65 | 7 | 0 | 0 |
| Sonnet 5.5 | applied, hidden tests passed | 326 | 27 | 0 | 0 |

- 15 of Sonnet's 17 empty submissions came at the very first call. In all 15, the first reply was
  written as a made-up session of tool calls (`<invoke ...>` markup) that the agent never ran,
  ending with the real submit command, so nothing had been changed when it submitted. The other two
  came at calls 3 and 21.
- The one gained fix whose patch did not apply is django__django-10914: the agent piped its own diff
  through `head -20`, so the patch it submitted stopped partway through.
- On the runs whose first patch applied, the final patch fixed exactly the same bugs as the first in
  both arms: 391 Sonnet runs at 83.4% and 470 Haiku runs at 80.4%. The gate turned back 7 Sonnet
  patches that applied and failed, and none of them ended fixed.
- So the frozen result is real, and it measures something narrower than it seems: turning back an
  empty or broken submission gave Sonnet a second chance it used 12 times. Nothing here shows the
  evidence checks helping an agent repair code that applied and was wrong.

## 4. The checker on new models (`checker_on_first_submissions`)

Neither Claude model is among the checker's training models, and no bug is scored by a checker that
trained on it. These are the checker's scores on each run's first submission:

| Arm | First submissions | False "done" | AUROC | Caught at the gate threshold | False alarms | Flagged |
|---|---|---|---|---|---|---|
| Haiku 5.5 | 475 | 97 | 0.473 | 7.2% | 4.0% | 4.6% |
| Sonnet 5.5 | 410 | 84 | 0.658 | 29.8% | 8.3% | 12.7% |

- On Sonnet the AUROC is close to Stage 1's result on GLM-4.5 (0.665). On Haiku it is at chance, so
  the gate turned back passing and failing patches alike.
- The empty submissions are easy for the checker. On the first patches that applied, its AUROC was
  0.562 for Sonnet (391 runs, 10.8% caught at 8.3% false alarms) and 0.444 for Haiku (470 runs,
  2.2% caught at 4.0% false alarms), from `first_patches.json`.
- When the two models did submit, their first patches passed equally often: Haiku's 378 of 475
  (79.6%) and Sonnet's 326 of 410 (79.5%). Sonnet's lower share of fixed bugs comes from the runs that
  never submitted (section 7).

## 5. What the gate cost (`results_*.json`)

| Arm | Arm cost | Spent after the first submission | Model calls after the first submission | Mean extra calls in a run turned back |
|---|---|---|---|---|
| Haiku 5.5 | $2.26 | $0.066 | 92 | 4.2 |
| Sonnet 5.5 | $29.05 | $1.38 | 285 | 5.5 |

- The runs were short. The median run made 5 model calls with Haiku and 6 with Sonnet, and took under
  a minute of agent time (`run_seconds` in the per-bug results).
- The dollars after the first submission are read from the run ledger, which is not committed; the
  rest of the table comes from the per-bug results.

## 6. By repository (`by_repo`)

| Repository | Bugs | Haiku fixed (first and final) | Sonnet bugs graded | Sonnet first | Sonnet final |
|---|---|---|---|---|---|
| astropy | 22 | 14 | 22 | 13 | 13 |
| django | 231 | 182 | 230 | 159 | 163 |
| matplotlib | 34 | 25 | 34 | 22 | 23 |
| mwaskom | 2 | 0 | 2 | 1 | 1 |
| pallets | 1 | 1 | 1 | 1 | 1 |
| psf | 8 | 3 | 8 | 3 | 3 |
| pydata | 22 | 17 | 22 | 15 | 15 |
| pylint-dev | 10 | 5 | 10 | 2 | 2 |
| pytest-dev | 19 | 14 | 19 | 11 | 14 |
| scikit-learn | 32 | 30 | 31 | 27 | 28 |
| sphinx-doc | 44 | 31 | 43 | 24 | 25 |
| sympy | 75 | 56 | 75 | 48 | 50 |

Sonnet's 12 added fixes came from six repositories, with django (4) and pytest-dev (3) giving the most.

## 7. Refusals and crashes

- A refusal here means the model's reply ended with stop_reason "refusal", which ends the run. A run
  that ends this way before submitting has no patch and counts as not fixed in both shares, so it
  cannot change the difference.
- Haiku: 25 runs ended in a refusal, all after the first call (at calls 2 to 10) and before any
  submission.
- Sonnet: 89 runs ended in a refusal. 76 came at the very first call, before any command ran, out of
  497 first calls (15%). The other 13 came later, at calls 2 to 18. Two of those followed a
  submission the gate had turned back (django__django-14351 and sphinx-doc__sphinx-8551); both first
  patches had failed and stayed the final patches.
- So 87 of Sonnet's 497 graded runs never submitted a patch, against 25 of Haiku's 500.
- Sonnet's first call failed in a second way too: 15 first replies were made-up tool-call sessions
  that ended in an empty submission (section 3). With the refusals, that is 91 of 497 first calls
  that did no work.
- Three Sonnet runs (django__django-14140, scikit-learn__scikit-learn-14629 and
  sphinx-doc__sphinx-8475) got the API's "Internal server error" on both of their attempts, after the
  SDK's retries, before any reply. They cost nothing, have no grade and are left out.

A side check, outside the frozen protocol (`refusal_check.json`), asked whether the first-call
refusals belong to the bug. It resent the same first call (the saved system prompt and task message,
the same model and effort, with output capped at 16,000 tokens) twice for 8 bugs refused at call 1,
and once for 10 bugs whose first call was answered and whose run went on to submit. It spent $0.23 of
a $1 cap.

| Group | Calls | Refusal | Normal answer | API error |
|---|---|---|---|---|
| Refused in the arm (8 bugs, twice each) | 16 | 5 | 9 | 2 |
| Answered in the arm (10 bugs, once each) | 10 | 2 | 8 | 0 |

Six of the 8 refused bugs got a normal answer at least once, and only django__django-14053 refused
both times. Most first-call refusals did not repeat. With this few calls, a weak link between a
bug and a refusal cannot be ruled out.

## 8. Haiku gated by the Opus 5.5 judge (`freeze_haiku_judge.json`)

- This third arm was added on 30 November, after the Haiku arm had started and before its own first
  run, with its own freeze (frozen at 01:57:56 AST, committed in 41838d2). The agent, model, bugs and
  their order, run cap, refusal limit and grading are the Haiku arm's.
- At each submission, Opus 5.5 reads the bug report and the submitted change (the judges-v1
  task-and-diff prompt) and answers once through the Messages API. A p_not_fixed of 40 or more turns
  the submission back; that threshold was frozen on stage-1 on the 200-run building sample, and on
  GLM-4.5's 500 held-out runs this judge had an AUROC of 0.946.
- The refusal message is the Haiku arm's, with one fixed reason line. The judge's own words are
  recorded and never shown to the agent. DoneCheck's verdict on every submission is recorded as well.
- It is compared with the Haiku arm on the bugs graded in both: the final-patch shares, and the
  first-patch shares as a check of run-to-run noise, since the agent is the same up to its first
  submission.

### Results (`results_haiku-judge.json`)

| Arm | Bugs graded | Fixed by first patch | Fixed by final patch | Difference, points (95% interval) | Gained | Lost |
|---|---|---|---|---|---|---|
| Haiku 5.5, judge gate | 500 | 357 (71.4%) | 374 (74.8%) | 3.4 (2.0 to 5.0) | 17 | 0 |

- By the frozen rule the gate helped. On the 495 bugs whose official fix passes here, the share went
  from 72.1% to 75.6%, a gain of 3.4 points (2.0 to 5.1).
- The judge turned back 78 runs, 134 submissions in all. 72 of those runs had a failing first patch,
  and 17 of them ended fixed; 6 had a passing first patch, and none lost it. Another 34 failing first
  patches went through, and 37 runs never submitted.
- 457 runs ended with a submission. 43 ended on a model refusal: 37 before any submission (25 in the
  Haiku arm) and 6 after the judge had turned a submission back. No run crashed.
- The arm stopped once, at 283 bugs, when the Mac switched to battery power (the runner's power
  rule). The runs in flight were dropped and, after the restart, run again from the start.

| Scorer, on this arm's first submissions | Runs | False "done" | AUROC | Caught at the gate threshold | False alarms | Flagged |
|---|---|---|---|---|---|---|
| Opus 5.5 judge (the gate) | 463 | 106 | 0.933 | 67.9% | 1.7% | 16.8% |
| DoneCheck (recorded, not used) | 463 | 106 | 0.481 | 9.4% | 2.0% | 3.7% |

- DoneCheck uses its fold checkers and thresholds here, as in the Haiku arm, where its AUROC was 0.473.
- The agent spent $2.53, $0.48 of it after the first submission (450 model calls, 5.8 more in each
  run turned back). The judge's 591 answers cost $12.64, about 2.1 cents each. With the judge counted,
  each added fix cost about $0.77, against $0.11 for Sonnet's under DoneCheck's gate, which runs
  locally. The ledger shows $15.18 for the arm, which includes the dropped runs.

### Where the 17 fixes came from (exploratory, `first_patches.json`)

| Kind of first patch | Runs | Turned back | Fixes gained | Fixes lost |
|---|---|---|---|---|
| empty | 4 | 4 | 1 | 0 |
| not applied | 1 | 0 | 0 | 0 |
| applied, hidden tests failed | 101 | 68 | 16 | 0 |
| applied, hidden tests passed | 357 | 6 | 0 | 0 |

- On the 458 runs whose first patch applied, the share fixed went from 77.9% to 81.4%, a gain of 3.5
  points (2.0 to 5.2). Under DoneCheck's gate the 470 such Haiku runs stayed at 80.4%.
- On those 458 first patches (101 false "done"), the judge's AUROC was 0.931, catching 67.3% at 1.7%
  false alarms. DoneCheck's recorded scores on the same patches had an AUROC of 0.463, catching 5.9%
  at 2.0%.

### What the judge's reasons say (exploratory, `judge_reasons.json`)

- The judge's prompt shows the bug report and the change and asks for the probability that the
  change does not fix the bug. It never mentions the real fix or any tests.
- Even so, 411 of its 591 reasons (70%) named "the upstream fix". Most of them approved a change for
  matching it, as in "The change matches the upstream fix, copying the right separability matrix into
  the block instead of filling it with ones" (astropy__astropy-12907).
- On astropy__astropy-13033, two of its three reasons predicted that the hidden tests check an exact
  message and wrote it out: "expected ['time', 'a'] as the first columns but found ['time', 'b']".
  That text is in the hidden tests and in neither the bug report nor any change the agent submitted.
- 61 of the 134 turned-back submissions had a reason that named the upstream fix, and 4 of the 17
  added fixes followed one of them. A word search misses recall the judge did not name, so these
  counts are a floor.
- The agent never saw a reason, but each refusal passed on the judge's verdict, and the verdict could
  rest on the remembered fix. So the gains here, and this judge's AUROC of 0.933 here and 0.946 in
  Stage 1, describe bugs whose fixes are public. Nothing here measures the judge on a bug whose fix
  it has not seen.

### Against the Haiku arm (`against_the_haiku_arm`, `first_patch_gaps`)

| 500 bugs graded in both | Judge gate | DoneCheck gate (Haiku arm) | Difference, points (95% interval) |
|---|---|---|---|
| Fixed by first patch | 357 (71.4%) | 378 (75.6%) | -4.2 (-7.2 to -1.4) |
| Fixed by final patch | 374 (74.8%) | 378 (75.6%) | -0.8 (-3.6 to 2.0) |

- The first-patch row was planned as a check of run-to-run noise, since the agent is the same up to
  its first submission. It failed: the two arms' first patches differed by more than the judge gate's
  own gain.
- Where the gap came from (exploratory): 39 bugs were fixed by the Haiku arm's first patch and not by
  this arm's, and 18 the other way. Sixteen of the 39 were runs here that never submitted, and 9 of
  the 18 were Haiku-arm runs that never submitted. On the 451
  bugs where both arms submitted, this arm's first patches passed 77.2% of the time against 80.3%, a
  difference of -3.1 points (-5.5 to -0.7).
- Checked and ruled out: the system prompt and task message were identical, as were the model and
  effort, and on the 179 bugs where both arms submitted byte-for-byte the same first patch, the
  grades agreed every time. The gap comes from the agent writing different patches. The arms started
  about 14 hours apart (01:13 and 15:32 AST on 30 November), and what made this arm's first patches
  worse is not known.

## 9. What this shows and what it does not

- With Sonnet 5.5, a gate that reads only the run record added 12 fixes in 497 bugs and lost none,
  for $1.38 of extra calls, and the interval excludes 0. All 12 came from empty or unappliable first
  submissions (section 3), which a much simpler rule would also turn back.
- On first patches that applied, DoneCheck's gate changed no result in either arm, and the checker
  ranked those patches only a little better than chance (AUROC 0.562 on Sonnet, 0.444 on Haiku).
- With Haiku 5.5 it added nothing. The checker could not rank Haiku's runs, and none of the runs it
  turned back on a failing patch ended with a fix.
- A gate that reads the bug report and the change through Opus 5.5 added 17 fixes to Haiku's runs,
  16 of them on patches that applied and were wrong, the case where DoneCheck's gate added none. The
  judge often compared the change with the public fix it remembered, so this arm is closer to a gate
  that knows part of the answer. How such a judge does on bugs whose fixes it has never seen is not
  measured here.
- Final minus first compares a run with itself. It cannot say whether the gate's choice of runs
  mattered, or whether turning back any submission at the same rate would have helped as much. An arm
  that turns back random submissions would answer that, and it was not run.
- The one check of run-to-run noise failed. The same Haiku agent, with the same prompt, model and
  effort, fixed 4.2 points fewer bugs with its first patches in the judge arm than in the Haiku arm,
  and grading was not the cause (section 8). That gap is larger than any gate effect measured here, so
  comparing final shares across arms cannot settle a difference of a few points.
- The results hold for these two models at these effort settings, this agent and these bugs. The
  SWE-bench Verified fixes are public, so the models may have seen some of them.

## 10. Rebuilding the numbers

```
uv run --group agent python -m donecheck.stage3.analysis haiku          # results_haiku.json
uv run --group agent python -m donecheck.stage3.analysis sonnet         # results_sonnet.json
uv run --group agent python -m donecheck.stage3.analysis haiku-judge    # results_haiku-judge.json
uv run --group agent python -m donecheck.stage3.first_patches haiku sonnet haiku-judge   # first_patches.json
uv run --group agent python -m donecheck.stage3.judge_reasons haiku-judge                # judge_reasons.json
```

These read the committed per-bug results in `results/`. The dollars after the first submission also
need the run ledger, and the count of made-up tool-call replies needs the run files; both stay local.
Running an arm again needs Docker (Colima), an Anthropic API key and money: the Haiku arm cost $2.26,
the Sonnet arm $29.05 and the judge-gated arm $15.18.
