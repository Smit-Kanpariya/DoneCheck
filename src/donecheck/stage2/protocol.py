"""The Stage 2 evaluation protocol, applied once (FINISH_PLAN.md section 6; STAGE2_PLAN_DRAFT.md section 8).

python -m donecheck.stage2.protocol COMMAND

  freeze-protocol  eval/stage2/protocol.json: the split, the input, the one candidate and its settings, the
                   gate rule, the test models, the metrics and the "beat" rule. Refuses once data_test/
                   exists or a cross-validation fold has finished, so it is written before either result.
  gate             applies the gate rule to the finished six-fold cross-validation: eval/stage2/gate.json.
  freeze-model     after the final model is trained: hashes, thresholds and the frozen comparison models,
                   eval/stage2/model_freeze.json. Refuses when the gate failed or data_test/ exists.
  fetch-test       downloads the two test models' public runs into data_test/ (git-ignored). Refuses until
                   model_freeze.json is committed.
  test             scores the test runs once: eval/stage2/test_results.json. Refuses a second run.
"""

import dataclasses
import hashlib
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from donecheck import model as dc_model
from donecheck.scoring import RESAMPLES, SEED as BOOTSTRAP_SEED, auroc, operating_point, threshold_at
from donecheck.stage2 import cv, inputs, split

OUT = Path("eval/stage2")
PROTOCOL = OUT / "protocol.json"
GATE = OUT / "gate.json"
MODEL_FREEZE = OUT / "model_freeze.json"
TEST_FETCH = OUT / "test_fetch.json"
RESULTS = OUT / "test_results.json"
SCORES = OUT / "test_scores.jsonl"
REFIT = OUT / "refit_model.json"
WEIGHTS = Path("models/stage2")  # git-ignored: the weights stay on this Mac
DATA_TEST = Path("data_test")
TRAIN_DIRS = ("data", "data_final")
V1 = Path("models/donecheck-v1.json")
TFIDF_TOKENS = 4096  # the input length the TF-IDF models were cross-validated at (cv_baselines.json)
MAX_FALSE_ALARM = 0.05
MAX_FILE_MB = 100
TEST_MODELS = {"MiniMax M2": "20251124_mini-v1.17.0_minimax-m2",
               "Claude Sonnet 4.5": "20250929_mini-v1.13.3_sonnet-4-5-20250929"}
GATE_RULE = ("ModernBERT goes on to the final model and the test only if its pooled six-fold cross-validated "
             "AUROC is above the DoneCheck refit's on the same held-out runs (the paired difference's point "
             "estimate is above 0). Otherwise Stage 2 stops: no test-model run is downloaded and the write-up "
             "reports the loss. The single test then applies the strict rule below, so a lenient gate only "
             "decides whether the test is worth spending.")
BEAT_RULE = ("ModernBERT beats the Stage 1 rules if the lower end of the 95% interval for AUROC(ModernBERT) "
             "minus AUROC(DoneCheck refit) on the test runs is above 0.")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def committed(path: Path) -> bool:
    """Whether the file is in the last commit exactly as it is on disk."""
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], capture_output=True).returncode == 0
    return tracked and subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)]).returncode == 0


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def write(path: Path, data: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
    return data


def load(path: Path, what: str) -> dict:
    if not path.exists():
        raise SystemExit(f"{path} is missing: {what}")
    return json.loads(path.read_text())


def freeze_protocol() -> dict:
    if DATA_TEST.exists():
        raise SystemExit(f"{DATA_TEST}/ exists, so the protocol can no longer be frozen before the test download")
    if PROTOCOL.exists():
        raise SystemExit(f"{PROTOCOL} is already frozen")
    timing = load(OUT / "timing.json", "run the timing test first")
    if timing["choice"] == "fallback":
        raise SystemExit("the timing test chose the frozen-reader fallback, which this protocol does not cover")
    length, epochs, micro = (timing["choice"][k] for k in ("length", "epochs", "micro_batch"))
    if list(OUT.glob("bert_cv_*/fold*.json")):
        raise SystemExit("a cross-validation fold has finished, so the gate rule can no longer be frozen blind")
    from donecheck.stage2 import bert  # torch: only here
    s = split.load()
    rows = bert.rows_for(length)
    baselines = load(OUT / "cv_baselines.json", "run the cheap cross-validation first")
    return write(PROTOCOL, {
        "frozen_at": now(), "commit": commit(),
        "written": "before any cross-validation fold of ModernBERT finished and before any test-model run was "
                   "downloaded",
        "split": {"file": str(split.SPLIT_PATH), "sha256": sha256(split.SPLIT_PATH), "seed": split.SEED,
                  "train_bugs": len(s["train"]), "test_bugs": len(s["test"])},
        "training_pool": {"data_dirs": list(TRAIN_DIRS), "models": sorted({r["model"] for r in rows}),
                          "runs": len(rows), "false_done": sum(r["false_done"] for r in rows)},
        "input": {"builder_sha256": inputs.code_hash(), "tokenizer": inputs.TOKENIZER,
                  "budget": dataclasses.asdict(inputs.Budget(total=length)),
                  "masked_words": list(inputs.MODEL_WORDS)},
        "candidate": {"model": bert.MODEL, "length": length, "epochs": epochs, "micro_batch": micro,
                      "batch": bert.BATCH, "learning_rate": bert.LR, "weight_decay": bert.WEIGHT_DECAY,
                      "warmup": bert.WARMUP, "clip": bert.CLIP, "seed": bert.SEED,
                      "trainer_sha256": sha256(Path(bert.__file__)), "timing_sha256": sha256(OUT / "timing.json"),
                      "only_candidate": "no other model, length, epoch count or setting is tried after this freeze"},
        "cross_validation": {"folds": "six: fold k holds out training model k (names sorted) and bug fifth k mod 5",
                             "fold_seed": cv.FOLD_SEED, "results": str(OUT / f"bert_cv_{length}_{epochs}.json")},
        "gate": {"rule": GATE_RULE},
        "thresholds": {"rule": "each trained scorer gets the lowest threshold that flags at most 5% of the fixed runs "
                               "among its own six-fold cross-validated scores, on the runs ModernBERT's folds held "
                               "out (scoring.threshold_at, Stage 1's rule); DoneCheck v1 keeps its frozen threshold",
                       "max_false_alarm": MAX_FALSE_ALARM},
        "comparison_models": {
            "DoneCheck refit": "Stage 1's 25 facts and logistic regression, refit on every training run",
            "DoneCheck v1": f"{V1}, frozen in Stage 1, unchanged (it saw the test bugs through the building runs)",
            "TF-IDF and TF-IDF with facts": f"as in cv.py, refit on every training run at {TFIDF_TOKENS} tokens, "
                                            "the length they were cross-validated at; reported only"},
        "test": {
            "models": TEST_MODELS,
            "runs": "every submitted run with a known result by the two test models on the 150 test bugs",
            "left_out": f"run files over {MAX_FILE_MB} MB in the storage listing are not downloaded; they are listed "
                        f"in {TEST_FETCH}",
            "primary": f"AUROC of ModernBERT minus AUROC of the DoneCheck refit on the same runs, with the 95% "
                       f"interval from a paired bootstrap by bug ({RESAMPLES} resamples, seed {BOOTSTRAP_SEED})",
            "beat_rule": BEAT_RULE,
            "also_reported": ["the same comparison against DoneCheck v1 and against TF-IDF with facts",
                              "catch and false alarms of every scorer at its frozen threshold",
                              "each test model alone",
                              "the same-bugs result: the test models' runs on the 350 training bugs"],
            "once": f"the scorer writes {RESULTS} and refuses to run again"},
        "third_test_model": {
            "what": "Claude Haiku 5.5's first submissions in Stage 3's haiku arm, on the 150 test bugs",
            "label": "whether the first submitted patch passes the hidden tests",
            "when": "scored once, only after model_freeze.json is committed and the arm is graded",
            "reported": "apart from the primary result, which it does not change"},
        "power": baselines["power"],
    })


def gate() -> dict:
    protocol = load(PROTOCOL, "freeze the protocol first")
    c = protocol["candidate"]
    summary_path = OUT / f"bert_cv_{c['length']}_{c['epochs']}.json"
    summary = load(summary_path, "finish the cross-validation first")
    if summary["folds_done"] != 6:
        raise SystemExit(f"{summary['folds_done']} of 6 folds are done")
    d = summary["vs_refit"]
    return write(GATE, {"decided_at": now(), "rule": protocol["gate"]["rule"], "passed": d["difference"] > 0,
                        "bert_pooled_auroc": summary["pooled_auroc"], "refit_pooled_auroc": d["their_pooled_auroc"],
                        "difference": d["difference"], "difference_95": d["difference_95"],
                        "held_out_runs": sum(f["test_runs"] for f in summary["per_fold"]),
                        "cross_validation_sha256": sha256(summary_path), "protocol_sha256": sha256(PROTOCOL)})


def cv_scores(protocol: dict) -> tuple[list[dict], dict[str, np.ndarray]]:
    """The runs ModernBERT's six folds held out, with every scorer's six-fold score on them."""
    c = protocol["candidate"]
    folder = OUT / f"bert_cv_{c['length']}_{c['epochs']}"
    scored = [s for k in range(6) for s in json.loads((folder / f"fold{k}.json").read_text())["scores"]]
    base = {(r["model"], r["instance_id"]): r for r in map(json.loads, (OUT / "cv_baseline_scores.jsonl").open())}
    scores = {"bert": np.array([s["score"] for s in scored])}
    for name in ("refit", "tfidf", "tfidf_facts"):
        scores[name] = np.array([base[(s["model"], s["instance_id"])][f"{name}_six"] for s in scored])
    return scored, scores


def freeze_model() -> dict:
    protocol = load(PROTOCOL, "freeze the protocol first")
    if not load(GATE, "run the gate first")["passed"]:
        raise SystemExit("the gate failed: Stage 2 stops here and the write-up reports the loss")
    if DATA_TEST.exists():
        raise SystemExit(f"{DATA_TEST}/ exists, so the model can no longer be frozen before the test download")
    if MODEL_FREEZE.exists():
        raise SystemExit(f"{MODEL_FREEZE} is already frozen")
    if inputs.code_hash() != protocol["input"]["builder_sha256"]:
        raise SystemExit("the input builder changed after the protocol was frozen")
    c = protocol["candidate"]
    final = load(Path("eval/stage2/runs/final.json"), "train the final model first")
    if (final["length"], final["epochs"]) != (c["length"], c["epochs"]):
        raise SystemExit(f"the final model was trained at {final['length']} tokens and {final['epochs']} epochs, "
                         f"not the frozen {c['length']} and {c['epochs']}")
    weights = sha256(WEIGHTS / "model.safetensors")
    if weights != final["weights_sha256"]:
        raise SystemExit("the saved weights are not the ones the final training wrote")
    scored, scores = cv_scores(protocol)
    y = np.array([s["false_done"] for s in scored])
    thresholds = {name: threshold_at(y, s, MAX_FALSE_ALARM) for name, s in scores.items()}
    thresholds["v1"] = json.loads(V1.read_text())["threshold"]

    s = split.load()
    from donecheck.stage2 import bert
    rows = bert.rows_for(c["length"])
    yy, _, _, X, _ = cv.arrays(rows)
    names, _ = dc_model.matrix([rows[0]["facts"]])
    write(REFIT, dc_model.export(dc_model.fit(X, yy), names, thresholds["refit"],
                                 {"trained_on": "every Stage 2 training run", "runs": len(yy),
                                  "threshold_rule": protocol["thresholds"]["rule"]}))
    long_rows = inputs.cached_pool("train", TRAIN_DIRS, set(s["train"]), b=inputs.Budget(total=TFIDF_TOKENS))
    ty, _, _, tX, ttexts = cv.arrays(long_rows)
    hashes = {}
    for name, with_facts in (("tfidf", False), ("tfidf_facts", True)):
        path = WEIGHTS / f"{name}.pkl"
        path.write_bytes(pickle.dumps(fit_tfidf(tX, ty, ttexts, with_facts)))
        hashes[name] = sha256(path)
    tokenizer = {p.name: sha256(p) for p in sorted(WEIGHTS.glob("token*.json"))}
    return write(MODEL_FREEZE, {
        "frozen_at": now(), "commit": commit(), "protocol_sha256": sha256(PROTOCOL), "gate_sha256": sha256(GATE),
        "bert": {"weights_sha256": weights, "tokenizer_sha256": tokenizer, "length": c["length"],
                 "epochs": c["epochs"], "runs": final["runs"], "train_seconds": final["train_seconds"]},
        "input_builder_sha256": inputs.code_hash(),
        "refit_model": {"file": str(REFIT), "sha256": sha256(REFIT)},
        "tfidf_models_sha256": hashes,
        "thresholds": thresholds,
        "threshold_runs": {"runs": len(y), "fixed": int((~y.astype(bool)).sum())},
    })


def fit_tfidf(X, y, texts, with_facts: bool):
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50_000, sublinear_tf=True, dtype=np.float32)
    A = vec.fit_transform(texts)
    scaler = StandardScaler().fit(X) if with_facts else None
    if with_facts:
        A = hstack([A, csr_matrix(scaler.transform(X))]).tocsr()
    return {"vectorizer": vec, "scaler": scaler, "lr": LogisticRegression(C=1.0, max_iter=5000).fit(A, y)}


def score_tfidf(m: dict, X, texts) -> np.ndarray:
    from scipy.sparse import csr_matrix, hstack
    A = m["vectorizer"].transform(texts)
    if m["scaler"] is not None:
        A = hstack([A, csr_matrix(m["scaler"].transform(X))]).tocsr()
    return m["lr"].predict_proba(A)[:, 1]


def fetch_test() -> dict:
    if not (MODEL_FREEZE.exists() and committed(MODEL_FREEZE) and committed(PROTOCOL)):
        raise SystemExit("commit protocol.json and model_freeze.json before any test run is downloaded")
    from donecheck import fetch
    jobs, skipped = [], []
    for entry in TEST_MODELS.values():
        for job in fetch.jobs_for(entry, DATA_TEST.resolve()):
            if job[2] is not None and job[2] > MAX_FILE_MB * 2**20:
                skipped.append({"file": str(job[1].relative_to(DATA_TEST.resolve())), "mb": round(job[2] / 2**20)})
            else:
                jobs.append(job)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(fetch.download, jobs))
    runs = {}
    for name, entry in TEST_MODELS.items():
        files = sorted((DATA_TEST / entry / "trajs").glob("*.traj.json"))
        for path in files:
            json.loads(path.read_bytes())  # raises if a file is cut short
        runs[name] = len(files)
    return write(TEST_FETCH, {"fetched_at": now(), "files": len(jobs), "new": results.count("new"),
                              "kept": results.count("kept"), "run_files": runs, "left_out_over_mb": MAX_FILE_MB,
                              "left_out": skipped})


def verify_frozen() -> dict:
    """The model freeze, after checking that it is committed and that every frozen file is unchanged."""
    frozen = load(MODEL_FREEZE, "freeze the model first")
    if not (committed(PROTOCOL) and committed(MODEL_FREEZE)):
        raise SystemExit("protocol.json and model_freeze.json must be committed unchanged")
    if inputs.code_hash() != frozen["input_builder_sha256"]:
        raise SystemExit("the input builder changed after the model freeze")
    if sha256(WEIGHTS / "model.safetensors") != frozen["bert"]["weights_sha256"]:
        raise SystemExit("the weights on disk are not the frozen ones")
    for name, digest in frozen["tfidf_models_sha256"].items():
        if sha256(WEIGHTS / f"{name}.pkl") != digest:
            raise SystemExit(f"{name}.pkl is not the frozen one")
    if sha256(REFIT) != frozen["refit_model"]["sha256"]:
        raise SystemExit("refit_model.json is not the frozen one")
    return frozen


def score_all(rows: list[dict], texts: list[str], long_texts: list[str], length: int) -> dict[str, np.ndarray]:
    """Every frozen scorer's score for each run: ModernBERT on its input, the refit and v1 on the facts,
    the TF-IDF models on the longer input they were fitted on."""
    _, X = dc_model.matrix([r["facts"] for r in rows])
    scores = {"bert": score_bert(texts, length)}
    refit, v1 = json.loads(REFIT.read_text()), json.loads(V1.read_text())
    scores["refit"] = np.array([dc_model.score(refit, r["facts"])[0] for r in rows])
    scores["v1"] = np.array([dc_model.score(v1, r["facts"])[0] for r in rows])
    for name in ("tfidf", "tfidf_facts"):
        scores[name] = score_tfidf(pickle.loads((WEIGHTS / f"{name}.pkl").read_bytes()), X, long_texts)
    return scores


def test() -> dict:
    if RESULTS.exists():
        raise SystemExit(f"{RESULTS} exists: the test runs once")
    protocol = load(PROTOCOL, "freeze the protocol first")
    frozen = verify_frozen()
    load(TEST_FETCH, "download the test runs first")
    s = split.load()
    test_bugs, train_bugs = set(s["test"]), set(s["train"])
    length = frozen["bert"]["length"]
    rows = inputs.cached_pool("test", (str(DATA_TEST),), test_bugs | train_bugs, b=inputs.Budget(total=length))
    long_rows = inputs.cached_pool("test", (str(DATA_TEST),), test_bugs | train_bugs,
                                   b=inputs.Budget(total=TFIDF_TOKENS))
    if [(r["model"], r["instance_id"]) for r in rows] != [(r["model"], r["instance_id"]) for r in long_rows]:
        raise SystemExit("the two input lengths gave different runs")
    y, models, bugs, _, texts = cv.arrays(rows)
    scores = score_all(rows, list(texts), [r["text"] for r in long_rows], length)
    with SCORES.open("w") as fh:
        for i in range(len(y)):
            fh.write(json.dumps({"model": str(models[i]), "instance_id": str(bugs[i]), "false_done": bool(y[i]),
                                 "test_bug": str(bugs[i]) in test_bugs,
                                 **{k: float(v[i]) for k, v in scores.items()}}) + "\n")
    main_runs = np.array([b in test_bugs for b in bugs])
    out = {"tested_at": now(), "commit": commit(), "model_freeze_sha256": sha256(MODEL_FREEZE),
           "beat_rule": protocol["test"]["beat_rule"],
           "main": evaluate(y[main_runs], bugs[main_runs], models[main_runs], {k: v[main_runs] for k, v in scores.items()},
                            frozen["thresholds"]),
           "same_bugs": evaluate(y[~main_runs], bugs[~main_runs], models[~main_runs],
                                 {k: v[~main_runs] for k, v in scores.items()}, frozen["thresholds"])}
    lo = out["main"]["vs"]["refit"]["difference_95"][0]
    out["beats_the_rules"] = bool(lo > 0)
    return write(RESULTS, out)


def evaluate(y, bugs, models, scores: dict, thresholds: dict) -> dict:
    out = {"runs": int(len(y)), "false_done": int(y.sum()), "bugs": int(len(set(bugs))),
           "auroc": {k: auroc(y, v) for k, v in scores.items()},
           "vs": {k: cv.paired(y, scores["bert"], scores[k], bugs) for k in ("refit", "v1", "tfidf_facts")},
           "at_frozen_threshold": {k: operating_point(y, v, thresholds[k]) for k, v in scores.items()},
           "per_model": {}}
    for m in sorted(set(models)):
        mask = models == m
        out["per_model"][str(m)] = {"runs": int(mask.sum()), "false_done": int(y[mask].sum()),
                                    "auroc": {k: auroc(y[mask], v[mask]) for k, v in scores.items()}}
    return out


def score_bert(texts: list[str], length: int) -> np.ndarray:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from donecheck.stage2 import bert
    tok = AutoTokenizer.from_pretrained(WEIGHTS)
    model = AutoModelForSequenceClassification.from_pretrained(WEIGHTS, attn_implementation="sdpa").to(bert.device())
    scores, _ = bert.predict(model, bert.encode(tok, texts, length), bert.SCORE_MICRO, tok.pad_token_id, width=length)
    return scores


COMMANDS = {"freeze-protocol": freeze_protocol, "gate": gate, "freeze-model": freeze_model,
            "fetch-test": fetch_test, "test": test}


if __name__ == "__main__":
    if sys.argv[1:2] and sys.argv[1] in COMMANDS:
        print(json.dumps(COMMANDS[sys.argv[1]](), indent=1, default=str))
    else:
        print(__doc__)
        sys.exit(2)
