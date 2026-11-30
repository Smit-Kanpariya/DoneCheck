# DoneCheck Stage 2: a fine-tuned small model against the rules

Stage 2 asked whether a small language model, fine-tuned on run records, ranks false "done" claims
better than Stage 1's rules. There was one candidate: ModernBERT-base, reading 2,048 tokens of each
run and trained for one epoch. Before any result existed, a gate was frozen. The model would go on to
the test only if its cross-validated AUROC on the training models came out above that of the rules
refit on the same runs.

It did not pass. On the 405 runs that the six cross-validation folds held out, ModernBERT's pooled
AUROC was 0.680 and the refit rules' was 0.715. The difference was -0.035, with a 95% interval of
-0.093 to 0.025 (paired bootstrap by bug). Under the frozen protocol Stage 2 stops here: no final
model was trained, no test-model run was downloaded and the test was never scored.

Every number below comes from a file in `eval/stage2/`, named in each section.

## 1. The frozen protocol (`protocol.json`)

- `protocol.py` wrote the protocol at 00:11:58 AST on 30 November 2026, from commit 273c103, and it
  was committed in 470689b. No ModernBERT fold had finished and no test-model run had been
  downloaded; the command refuses to write it once either has happened.
- It fixes the bug split, the input builder (by hash), the one candidate and all its settings, the
  gate rule, the threshold rule, the comparison models, the two test models, the primary measure and
  the "beat" rule. It also says that no other model, length, epoch count or setting is tried after
  the freeze.
- The gate is lenient on purpose, because it only decides whether the test is worth running: the
  point estimate of ModernBERT's pooled AUROC minus the refit's must be above 0. The test would
  have used a strict rule: ModernBERT beats the rules only if the lower end of the 95% interval for
  that difference on the test runs is above 0.

## 2. Data and split (`split.json`, `protocol.json`)

- The 500 SWE-bench Verified bugs were split by repository, reading only bug ids: 30% of each
  repository's bugs went to the test set (largest-remainder rounding, then a seeded draw, seed
  20261130). That gives 350 training bugs and 150 test bugs; Django has 69 of the test bugs and
  sympy 22.
- The training runs are every submitted run with a known result by the six Stage 1 models on the
  350 training bugs: 2,036 runs, 1,111 of them false "done" (54.6%). The models are DeepSeek V3.2
  reasoner, Devstral 2512, GLM-4.5, GPT-5 nano, gpt-oss-120b and Kimi K2 Instruct. GLM-4.5 was
  Stage 1's final test model; Stage 2 trains on it and keeps two new models for its own test.
- The test models were fixed in the freeze: MiniMax M2 and Claude Sonnet 4.5, from their public
  mini-SWE-agent runs on the 150 test bugs. Their runs were never downloaded.

## 3. What the model reads (`inputs.py`; budget in `protocol.json`)

- One text per submitted run, at most 2,048 ModernBERT tokens. It starts with the bug report (at
  most 15% of the budget), then the run's steps, kept from the end backward so the last edit and the
  checks after it always stay in, then the final diff (at most 30%, plus whatever the steps leave).
- Each step shows the start of its note (64 tokens), the start of its command (96) and the end of
  its output (160), where test summaries and tracebacks finish.
- The text never contains the hidden-test result, the exit status, the cost, the number of API calls,
  the model's name or the agent version. Model family names are masked (15 words such as "kimi",
  "claude" and "gpt"), and the two agent versions' submit words become one word.
- In the timing sample the inputs averaged 1,866 of the 2,048 tokens (`timing.json`).

## 4. The candidate and its training (`bert.py`; settings in `protocol.json`)

- ModernBERT-base (`answerdotai/ModernBERT-base`) as a two-label classifier: AdamW at learning rate
  5e-5 with weight decay 0.01, 10% warm-up then linear decay, gradient clipping at 1.0, an effective
  batch of 8 with one sequence per micro-step, bf16 autocast and gradient checkpointing, seed
  20261130. It trained on this Mac's GPU (PyTorch 2.15 on MPS) under the heat rule of 5 minutes of
  work and 5 of rest.
- A timing run before the freeze picked the length and epochs (`timing.json`). The rule took the first
  of (2,048 tokens, 2 epochs), (2,048, 1) and (1,536, 1) that fit in memory and whose six folds
  needed at most 4 GPU hours. Two epochs needed an estimated 5.5 hours, so the choice was 2,048
  tokens and one epoch, estimated at 2.8 hours.
- The six folds took 2.75 hours of training in all, 27 to 28 minutes each, and scoring a held-out fold
  took about 11 seconds (`bert_cv_2048_1/fold*.json`).
- A first attempt, before the freeze, ran out of GPU memory at step 7 with two sequences per
  micro-step. The trainer moved to one fixed-length sequence per micro-step, the timing was redone,
  and only then was the protocol frozen (commit 273c103). No fold had finished, so no held-out score
  existed at that point.

## 5. How it was scored (`cv.py`)

- There are six folds, one per training model. Fold k holds out model k (names sorted) and bug fifth
  k mod 5. It trains on the other five models' runs on the other four fifths of the bugs and scores
  model k's runs on fifth k. Every scored run therefore comes from a model and from bugs the fit never
  saw, as in the planned test.
- The folds held out 405 runs in all, 65 to 70 each, and 226 of them were false "done" (55.8%).
- The measure is the AUROC of the pooled held-out scores. Intervals come from 2,000 paired resamples
  of whole bugs (seed 20261117), as in Stage 1.
- The same folds scored three cheaper models, each refit inside every fold: the DoneCheck refit
  (Stage 1's 25 facts and logistic regression), TF-IDF of the text with logistic regression, and TF-IDF
  with the 25 facts added. The TF-IDF models read 4,096 tokens from the same input builder, while
  ModernBERT read 2,048.

## 6. Results

Pooled over the same 405 held-out runs (`bert_cv_2048_1.json`, `cv_baselines.json`):

| Scorer | Reads | Pooled AUROC | Mean of the fold AUROCs |
|---|---|---|---|
| DoneCheck refit | 25 facts | 0.715 | 0.730 |
| TF-IDF | 4,096 tokens | 0.677 | 0.666 |
| TF-IDF with facts | 4,096 tokens and 25 facts | 0.736 | 0.740 |
| ModernBERT-base | 2,048 tokens | 0.680 | 0.656 |

Paired differences in AUROC on those runs:

| Comparison | Difference | 95% interval |
|---|---|---|
| ModernBERT minus DoneCheck refit (the gate) | -0.035 | -0.093 to 0.025 |
| ModernBERT minus TF-IDF | 0.003 | -0.044 to 0.052 |
| ModernBERT minus TF-IDF with facts | -0.055 | -0.112 to -0.002 |
| TF-IDF minus DoneCheck refit | -0.038 | -0.105 to 0.027 |
| TF-IDF with facts minus DoneCheck refit | 0.021 | -0.001 to 0.041 |

AUROC in each fold:

| Fold | Held-out model | Runs | Refit | TF-IDF | TF-IDF with facts | ModernBERT |
|---|---|---|---|---|---|---|
| 0 | deepseek-v3.2-reasoner | 70 | 0.687 | 0.667 | 0.699 | 0.673 |
| 1 | devstral-2512 | 67 | 0.618 | 0.659 | 0.652 | 0.590 |
| 2 | glm-4.5 | 70 | 0.827 | 0.718 | 0.833 | 0.730 |
| 3 | gpt-5-nano | 66 | 0.706 | 0.511 | 0.668 | 0.484 |
| 4 | gpt-oss-120b | 67 | 0.767 | 0.686 | 0.786 | 0.604 |
| 5 | kimi-k2-instruct | 65 | 0.777 | 0.755 | 0.802 | 0.856 |

ModernBERT was above the refit in one fold of six (Kimi K2, 0.856 against 0.777) and below 0.5 on
GPT-5 nano.

## 7. The gate (`gate.json`)

`python -m donecheck.stage2.protocol gate` applied the rule at 08:31:52 AST on 30 November and
wrote `passed: false`. The file also holds the hashes of the cross-validation summary and of the
protocol it was judged against.

## 8. What this shows and what it does not

- This one setup ranked the held-out runs worse than the 25 facts did, so by the rule frozen in
  advance it does not go to the test.
- The result covers one setup. One candidate was tried by design, and the interval still allows
  ModernBERT to be up to 0.025 above the refit on runs like these.
- These are cross-validation numbers on the training models. No test result exists.
- TF-IDF with facts had the best pooled AUROC, 0.021 above the refit (interval -0.001 to 0.041), and
  it beat ModernBERT with an interval that excludes 0. The protocol listed it as reported only, so it
  was never a candidate and has no test result. Promoting it now would mean choosing after seeing
  these numbers, which needs a new protocol and runs nobody has scored. The two test models' runs
  were never downloaded, so they would still qualify.
- The fold AUROCs swing widely (ModernBERT from 0.484 to 0.856) because each fold holds only 65 to
  70 runs. The pooled AUROC is the measure the protocol froze.
- Nothing here tests why ModernBERT lost. Untested guesses include the 2,048-token cut, one epoch
  over about 1,350 runs per fold, and the facts summing up the whole record: a failing check that
  later passes needs the early failure, which the cut can drop.

## 9. Not done, because the gate failed

- No final model was trained (`bert.py final`), and there is no `model_freeze.json` and no frozen
  threshold.
- No test-model run was downloaded and `data_test/` does not exist. The protocol's `freeze-model`
  command refuses after a failed gate, and `fetch-test` refuses until `model_freeze.json` is committed.
- The third test model, Claude Haiku 5.5's first submissions in Stage 3's haiku arm, was not scored.

## 10. Rebuilding the numbers

The training runs are the public runs that `donecheck fetch` puts in `data/` and `data_final/`
(git-ignored). Then:

```
uv run python -m donecheck.stage2.split                        # split.json
uv run python -m donecheck.stage2.cv                           # cv_baselines.json, cv_baseline_scores.jsonl
uv run --group train python -m donecheck.stage2.bert cv 2048 1   # bert_cv_2048_1.json, about 2.75 GPU hours
```

The ModernBERT run is seeded, but GPU training may not repeat to the last digit on other hardware.
