"""Cross-validation on the Stage 2 training runs only (STAGE2_PLAN_DRAFT.md section 8).

Six folds, one per training model. Fold k holds out the k-th model (names sorted) and the bug fifth
k mod 5 of the training bugs: it trains on the other models' runs of the other four fifths and scores
the held-out model's runs of the held-out fifth, the way the single test pairs new models with new
bugs. The cheap models also get all 30 model-and-fifth pairs, which scores every training run once.

Bars and cheap models (section 6, steps 0 and 1):
- refit: Stage 1's 25 facts and logistic regression, refit on Stage 2 training runs;
- tfidf: TF-IDF of the input text (words and word pairs, min_df 3, at most 50,000 terms,
  sublinear term counts) with logistic regression (C=1);
- tfidf_facts: the same text features with the 25 standardized facts added.
"""

import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from donecheck import model as dc_model
from donecheck.scoring import auroc, bootstrap

FOLD_SEED = 20261130
OUT = Path("eval/stage2")


def fifths(bugs) -> dict[str, int]:
    unique = sorted(set(map(str, bugs)))
    order = np.random.default_rng(FOLD_SEED).permutation(len(unique))
    return {unique[j]: pos % 5 for pos, j in enumerate(order)}


def folds(models: np.ndarray, bugs: np.ndarray, pairs: bool = False) -> list[dict]:
    """The six folds, or with pairs=True every model with every fifth (30)."""
    fifth_of = fifths(bugs)
    fifth = np.array([fifth_of[b] for b in bugs])
    names = sorted(set(models))
    chosen = [(m, f) for m in names for f in range(5)] if pairs else [(m, k % 5) for k, m in enumerate(names)]
    return [{"fold": k, "model": m, "fifth": f, "train": (models != m) & (fifth != f),
             "test": (models == m) & (fifth == f)} for k, (m, f) in enumerate(chosen)]


def arrays(rows: list[dict]):
    y = np.array([r["false_done"] for r in rows])
    models = np.array([r["model"] for r in rows])
    bugs = np.array([r["instance_id"] for r in rows])
    _, X = dc_model.matrix([r["facts"] for r in rows])
    texts = np.array([r["text"] for r in rows], dtype=object)
    return y, models, bugs, X, texts


def refit(X, y, train, test, texts=None):
    return dc_model.fit(X[train], y[train]).predict_proba(X[test])[:, 1]


def tfidf(X, y, train, test, texts, with_facts=False):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50_000, sublinear_tf=True, dtype=np.float32)
    A, B = vec.fit_transform(texts[train]), vec.transform(texts[test])
    if with_facts:
        scaler = StandardScaler().fit(X[train])
        A = hstack([A, csr_matrix(scaler.transform(X[train]))]).tocsr()
        B = hstack([B, csr_matrix(scaler.transform(X[test]))]).tocsr()
    return LogisticRegression(C=1.0, max_iter=5000).fit(A, y[train]).predict_proba(B)[:, 1]


SCORERS = {"refit": refit, "tfidf": tfidf,
           "tfidf_facts": lambda X, y, tr, te, texts: tfidf(X, y, tr, te, texts, with_facts=True)}


def cross_fit(name, X, y, texts, fold_list) -> tuple[np.ndarray, list[dict]]:
    """Scores for the runs the folds hold out (NaN elsewhere), and each fold's AUROC."""
    scores, per_fold = np.full(len(y), np.nan), []
    for f in fold_list:
        scores[f["test"]] = SCORERS[name](X, y, f["train"], f["test"], texts)
        per_fold.append({"fold": f["fold"], "model": f["model"], "fifth": f["fifth"],
                         "train_runs": int(f["train"].sum()), "test_runs": int(f["test"].sum()),
                         "auroc": auroc(y[f["test"]], scores[f["test"]])})
    return scores, per_fold


def paired(y, a, b, bugs, n=2000) -> dict:
    """AUROC of a minus AUROC of b on the same runs, with the paired 95% interval by bug."""
    lo, hi = bootstrap(bugs, lambda y_, a_, b_: auroc(y_, a_) - auroc(y_, b_), y, a, b, n=n)
    return {"difference": auroc(y, a) - auroc(y, b), "difference_95": [lo, hi]}


def power(y, a, b, models, bugs, draws=200, n=500, test_bugs=150, test_models=2, seed=FOLD_SEED) -> dict:
    """How wide the single test's interval for an AUROC difference is likely to be: draw 150 bugs and
    two models from the training runs, as many times as `draws`, and take the paired interval's width."""
    rng = np.random.default_rng(seed)
    names, unique = sorted(set(models)), sorted(set(bugs))
    halves, sizes = [], []
    for _ in range(draws):
        pick_m = rng.choice(names, test_models, replace=False)
        pick_b = rng.choice(unique, test_bugs, replace=False)
        m = np.isin(models, pick_m) & np.isin(bugs, pick_b)
        lo, hi = bootstrap(bugs[m], lambda y_, a_, b_: auroc(y_, a_) - auroc(y_, b_), y[m], a[m], b[m], n=n,
                           seed=int(rng.integers(1 << 31)))
        halves.append((hi - lo) / 2)
        sizes.append(int(m.sum()))
    half = float(np.median(halves))
    return {"draws": draws, "resamples": n, "median_runs": float(np.median(sizes)), "median_half_width": half,
            "difference_for_80pct_power": half * (1.96 + 0.84) / 1.96,
            "note": "the scores are cross-fitted refit and TF-IDF scores on training runs, a stand-in for the "
                    "test models' scores; a rough guide, not a guarantee"}


def run(rows: list[dict], out: Path = OUT, budget_tokens: int = 4096) -> dict:
    y, models, bugs, X, texts = arrays(rows)
    six, thirty = folds(models, bugs), folds(models, bugs, pairs=True)
    result = {"runs": len(y), "false_done": int(y.sum()), "models": sorted(set(models)), "bugs": len(set(bugs)),
              "input_tokens": budget_tokens, "fold_seed": FOLD_SEED, "six_folds": {}, "thirty_pairs": {}}
    scores6, scores30 = {}, {}
    for name in SCORERS:
        t = time.time()
        scores6[name], per_fold = cross_fit(name, X, y, texts, six)
        held = ~np.isnan(scores6[name])
        result["six_folds"][name] = {"per_fold": per_fold, "pooled_auroc": auroc(y[held], scores6[name][held]),
                                     "mean_fold_auroc": float(np.mean([f["auroc"] for f in per_fold])),
                                     "seconds": round(time.time() - t, 1)}
        print(name, "six folds", round(result["six_folds"][name]["pooled_auroc"], 3), flush=True)
    held = ~np.isnan(scores6["refit"])
    result["six_folds"]["held_out_runs"] = int(held.sum())
    for name in ("tfidf", "tfidf_facts"):
        result["six_folds"][name]["vs_refit"] = paired(y[held], scores6[name][held], scores6["refit"][held],
                                                       bugs[held])
    for name in SCORERS:
        t = time.time()
        scores30[name], per_pair = cross_fit(name, X, y, texts, thirty)
        result["thirty_pairs"][name] = {"auroc": auroc(y, scores30[name]),
                                        "per_model": {m: auroc(y[models == m], scores30[name][models == m])
                                                      for m in sorted(set(models))},
                                        "seconds": round(time.time() - t, 1)}
        print(name, "thirty pairs", round(result["thirty_pairs"][name]["auroc"], 3), flush=True)
    result["power"] = power(y, scores30["tfidf_facts"], scores30["refit"], models, bugs)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cv_baselines.json").write_text(json.dumps(result, indent=1) + "\n")
    with (out / "cv_baseline_scores.jsonl").open("w") as fh:
        for i in range(len(y)):
            fh.write(json.dumps({"model": str(models[i]), "instance_id": str(bugs[i]), "false_done": bool(y[i]),
                                 **{f"{k}_six": (None if np.isnan(v[i]) else float(v[i])) for k, v in scores6.items()},
                                 **{f"{k}_thirty": float(v[i]) for k, v in scores30.items()}}) + "\n")
    return result


def main(budget_tokens: int = 4096) -> None:
    from donecheck.stage2 import inputs, split
    s = split.load()
    rows = inputs.cached_pool("train", ("data", "data_final"), set(s["train"]), b=inputs.Budget(total=budget_tokens))
    run(rows, budget_tokens=budget_tokens)


if __name__ == "__main__":
    main()
