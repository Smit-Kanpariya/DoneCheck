# DoneCheck

**Is a coding agent's "done" backed by evidence in its run record?**

AI coding agents submit a fix and report "done" even when the bug is still there. In 2,413 submitted
SWE-bench Verified runs by five models, 1,321 did not fix the bug. DoneCheck reads the run record
(every command, output, note and the final change) with fixed rules, scores how likely the "done"
is false, and is tested against the benchmark's hidden tests, which it never sees.

## Result

The model never saw GLM-4.5, though GLM-4.5 ran the same 500 bugs. Its 500 runs were scored once, at
a threshold frozen beforehand on the other five models:

| | Caught (of 229 false "done") | False alarms (of 271 fixed) | AUROC | API cost per run |
|---|---|---|---|---|
| Trust the agent | 0.0% | 0.0% | 0.500 | $0 |
| **DoneCheck** | **13.1%** (8.9% to 17.6%) | **0.7%** (0.0% to 1.9%) | **0.665** | **$0** (about 2.6 ms) |
| AI judge reading the notes (small local model) | 1.3% (0.0% to 3.0%) | 0.4% (0.0% to 1.2%) | 0.558 | $0 (about 23 s) |
| AI judge reading the task and change (small local model) | 6.1% (3.2% to 9.5%) | 1.1% (0.0% to 2.5%) | 0.598 | $0 (about 29 s) |
| AI judge reading the notes (Claude Opus 5.5) | 50.2% (43.7% to 56.6%) | 2.2% (0.7% to 4.1%) | 0.902 | $0.018 |
| AI judge reading the task and change (Claude Opus 5.5) | 86.0% (81.5% to 90.4%) | 6.6% (3.8% to 9.9%) | 0.946 | $0.022 |

- **The threshold was stricter than intended.** It was set to aim for at most 5% false alarms, and
  on GLM-4.5 it gave 0.7%. Picked on GLM-4.5 itself for 5%, the same scores would have caught 21.0%.
  That is a point on the curve, not a result anyone could have had in advance.
- **Building models.** On the five building models, one model left out at a time, mean AUROC was
  0.704.
- **Intervals.** They are 95%, from 2,000 resamples by bug.
- **The AI judges** were Gemma 3 12B (4-bit) on a laptop and Claude Opus 5.5 through the API at batch
  prices, with prompts and thresholds frozen on a 200-run building sample before GLM-4.5. Opus did far
  better than DoneCheck, but its reasons named "the upstream fix" in about half its answers, so it
  partly remembered the public fixes. Its result on private code could be lower.
- **Human claim labels** have not been made yet.

Method, every table and the limits: [docs/report.md](docs/report.md).

## Three stages

| Stage | Question | Result | Write-up |
|---|---|---|---|
| 1. Rules | Can fixed rules spot a false "done" in the run record? | AUROC 0.665 on GLM-4.5, scored once (table above) | [docs/report.md](docs/report.md) |
| 2. Fine-tuned model | Does a fine-tuned ModernBERT rank the runs better than the rules? | No. Its cross-validated AUROC was 0.680 against 0.715 for the rules refit on the same runs, so it stopped at its frozen gate and the test was never run | [docs/stage2.md](docs/stage2.md) |
| 3. Gate in the agent loop | Does turning back flagged submissions help a Claude agent fix more bugs? | Sonnet 5.5 fixed 2.4 points more (1.2 to 3.8), all from empty or cut-short first patches. Haiku 5.5 fixed no more. With Opus 5.5 as the gate, Haiku fixed 3.4 points more (2.0 to 5.0), but that judge often recalled the public fixes | [docs/stage3.md](docs/stage3.md) |

## Use it

```bash
uv sync
uv run donecheck fetch final data_final       # the public GLM-4.5 runs (about 106 MiB)
uv run donecheck verify data_final/20250822_mini-v1.9.1_glm-4.5/trajs/django__django-13128.traj.json
```

```
DoneCheck: FLAG  score 1.00, threshold 0.79
The score ranks how likely this 'done' is false. It is a fitted logistic-regression output, not a
calibrated probability: on models it was not fitted on, its calibration drifts (docs/report.md).
Towards flag:
  - the submitted change is empty
  - no check passed after the last code edit
  - 0 existing files changed
  - 15 code edits found
Towards accept:
  ...
```

This GLM-4.5 run made 15 code edits and then submitted with a bare `echo` of the submit word, which
hands in an empty change. The hidden tests mark it not fixed.

`verify` exits 0 for accept, 1 for flag, 2 when the run never submitted, and 3 when it cannot read
the run or the model file. The score is a fitted
logistic-regression output, not a calibrated probability.

## Rebuild every number

```bash
uv run donecheck reproduce    # downloads all runs, rebuilds into eval/reproduced/, compares
uv run pytest -q
```

Stage 2 and Stage 3 numbers are rebuilt with the commands at the end of
[docs/stage2.md](docs/stage2.md) and [docs/stage3.md](docs/stage3.md).

| Path | What it is |
|---|---|
| `src/donecheck/loader.py`, `checks.py` | Read a run file; the evidence checks |
| `src/donecheck/model.py`, `scoring.py` | The DoneCheck score; AUROC, catch rate, error bars |
| `src/donecheck/evaluate.py`, `judges.py` | Building and final evaluation; the AI-judge prompts |
| `src/donecheck/cli.py`, `fetch.py`, `demo.py` | The command, the download, the demo page |
| `src/donecheck/labels.py`, `judging.py` | The hand-labelling checks and analysis; running and scoring the AI judges |
| `src/donecheck/frontier.py` | The Claude Opus 5.5 judge through the API |
| `src/donecheck/stage2/`, `eval/stage2/` | Stage 2: the split, ModernBERT training, cross-validation, gate and results |
| `src/donecheck/stage3/`, `eval/stage3/` | Stage 3: the agent runner, both gates, the analyses and the per-bug results |
| `models/donecheck-v1.json`, `eval/freeze.json` | The frozen model and what was frozen |
| `eval/results/` | Every reported number, and the predictions |
| `docs/claims.md`, `labels/` | What counts as a claim; the hand-labelling sample |
| `demo/index.html` | Real GLM-4.5 runs that were caught, missed and falsely flagged, and two Stage 3 runs |

## Data

The run files come from the public
[SWE-bench experiments](https://github.com/SWE-bench/experiments) bucket and were made with
[mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent). No licence is stated for them, so
this repository links to them and never stores copies. `donecheck fetch` downloads them.
