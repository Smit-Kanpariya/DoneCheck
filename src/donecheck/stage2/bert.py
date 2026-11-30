"""Fine-tune ModernBERT-base to predict a false "done", on this Mac's GPU (STAGE2_PLAN_DRAFT.md section 6).

A two-label sequence classifier with sdpa attention: AdamW (learning rate 5e-5, weight decay 0.01 except
biases and norms), 10% warm-up then linear decay, gradient clipping at 1.0 and an effective batch of 8,
with bf16 autocast and gradient checkpointing on the GPU. Every optimizer step calls the pace guard, so the GPU works 5 minutes and
rests 5, rests early when the Mac is warm and stops on a hard limit (FINISH_PLAN.md decision 5). Each
finished fold is written to disk, and a resumed run skips it.

Commands (python -m donecheck.stage2.bert ...):
  timing                 seconds per example at each input length; picks the length and epochs
  cv LENGTH EPOCHS       the six cross-validation folds
  final LENGTH EPOCHS    the final model on every training run, saved under models/stage2/
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Cap GPU memory at 40% of what macOS recommends (about 7.6 GB here), so a too-large batch fails with "out of memory"
# instead of pushing the whole Mac into swap (the first timing probe did that at 4,096 tokens).
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.4")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")  # must not exceed the high mark

import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from donecheck import guard
from donecheck.scoring import auroc
from donecheck.stage2 import cv, inputs, split

MODEL = inputs.TOKENIZER
LR, WEIGHT_DECAY, WARMUP, CLIP, BATCH = 5e-5, 0.01, 0.10, 1.0, 8
SEED = 20261130
# Tried in this order; the first whose whole cross-validation fits in GPU_HOURS is used. If none fits,
# the fallback is ModernBERT as a frozen reader with logistic regression on top (FINISH_PLAN.md section 6).
# 4,096 tokens was measured at 4.1 seconds a training example (eval/stage2/timing.json in commit bd98f27),
# about 9 GPU hours for one epoch, so it is no longer tried; 1,536 tokens is the last step before the fallback.
CANDIDATES = [(2048, 2), (2048, 1), (1536, 1)]
# One sequence per micro-step, each padded to the full length: a fixed shape keeps the GPU's memory from
# fragmenting. With batches padded only to their longest run, micro-batches of 2 at 2,048 tokens ran out
# of memory at step 7, and the 4,096-token timing at a micro-batch of 1 did too.
MICRO = 1
SCORE_MICRO = 4  # scoring keeps no gradients, so four sequences fit
GPU_HOURS = 4.0
OUT = Path("eval/stage2")
RUNS = OUT / "runs"  # git-ignored: logs and the stop file
STOP_FILE = RUNS / "STOP"
WEIGHTS = Path("models/stage2")


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def autocast(dev):
    return torch.autocast(device_type=dev.type, dtype=torch.bfloat16)


def make_pace(log_name: str) -> guard.Pace:
    return guard.Pace(work_minutes=5, rest_minutes=5, log=RUNS / f"{log_name}_pace.jsonl", stop_file=STOP_FILE)


def encode(tok, texts, max_len: int) -> list[list[int]]:
    return [tok(t, truncation=True, max_length=max_len)["input_ids"] for t in texts]


def pad(seqs: list[list[int]], pad_id: int, dev, width: int | None = None):
    width = width or max(map(len, seqs))
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)], mask[i, : len(s)] = torch.tensor(s), 1
    return ids.to(dev), mask.to(dev)


def new_model(dev, checkpointing: bool = True):
    """A fresh classifier. Gradient checkpointing keeps one layer's attention in memory at a time, at
    about a third more compute: without it, sdpa on this GPU stores every layer's full attention."""
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2, attn_implementation="sdpa")
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.to(dev)


def optimizer(model):
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "norm" not in n.lower()]
    rest = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "norm" not in n.lower())]
    return torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": rest, "weight_decay": 0.0}],
                             lr=LR)


def train(seqs, y, epochs: int, micro: int, pace: guard.Pace | None, pad_id: int, seed: int = SEED,
          max_steps: int | None = None, log=None, width: int | None = None):
    """Fine-tune a fresh model. Returns the model and the seconds spent on optimizer steps (rests excluded)."""
    dev = device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = new_model(dev)
    model.train()
    opt = optimizer(model)
    per_epoch = math.ceil(len(seqs) / BATCH)
    total = per_epoch * epochs if max_steps is None else max_steps
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * total), total)
    labels = torch.tensor(np.asarray(y, dtype=np.int64))
    work, step = 0.0, 0
    for epoch in range(epochs):
        order = rng.permutation(len(seqs))
        for start in range(0, len(order), BATCH):
            chunk = order[start: start + BATCH]
            t = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for m in range(0, len(chunk), micro):
                part = chunk[m: m + micro]
                ids, mask = pad([seqs[i] for i in part], pad_id, dev, width)
                with autocast(dev):
                    logits = model(input_ids=ids, attention_mask=mask).logits
                loss = F.cross_entropy(logits.float(), labels[part].to(dev), reduction="sum") / len(chunk)
                loss.backward()
                loss_sum += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            sched.step()
            if dev.type == "mps":
                torch.mps.synchronize()
            work += time.perf_counter() - t
            step += 1
            if log:
                log({"epoch": epoch, "step": step, "of": total, "loss": round(loss_sum, 4), "work_s": round(work, 1)})
            if pace:
                pace.tick()
            if max_steps is not None and step >= max_steps:
                return model, work
    return model, work


@torch.no_grad()
def predict(model, seqs, micro: int, pad_id: int, pace: guard.Pace | None = None,
            width: int | None = None) -> tuple[np.ndarray, float]:
    """P(false "done") for each input, and the seconds spent."""
    dev = device()
    model.eval()
    order = np.argsort([len(s) for s in seqs])
    out = np.zeros(len(seqs))
    t = time.perf_counter()
    for start in range(0, len(order), micro):
        part = order[start: start + micro]
        ids, mask = pad([seqs[i] for i in part], pad_id, dev, width)
        with autocast(dev):
            logits = model(input_ids=ids, attention_mask=mask).logits
        out[part] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        if pace:
            pace.tick()
    return out, time.perf_counter() - t


def rows_for(length: int) -> list[dict]:
    s = split.load()
    return inputs.cached_pool("train", ("data", "data_final"), set(s["train"]), b=inputs.Budget(total=length))


def logger(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(entry: dict) -> None:
        with path.open("a") as fh:
            fh.write(json.dumps({"t": time.strftime("%H:%M:%S"), **entry}) + "\n")
    return log


def free() -> None:
    """Release a dropped model's GPU memory now: autograd and checkpointing can leave reference cycles
    that only the cycle collector frees."""
    gc.collect()
    if device().type == "mps":
        torch.mps.empty_cache()


def fits(micro: int, length: int, pad_id: int, steps: int = 3) -> bool:
    """Whether a few optimizer steps at this micro-batch and full length run without running out of
    memory. One step is not enough: the optimizer's state only exists from the first step's end, and
    a micro-batch of 2 that passed a one-step probe ran out of memory at step 7 of the first fold."""
    seqs = [[pad_id + 1] * length for _ in range(BATCH * steps)]
    try:
        model, _ = train(seqs, [0, 1] * (BATCH * steps // 2), 1, micro, None, pad_id, max_steps=steps, width=length)
        del model
        return True
    except RuntimeError as err:
        if "out of memory" not in str(err).lower():
            raise
        return False
    finally:
        free()


def timing(steps: int = 6) -> dict:
    """Seconds per training and scoring example at each candidate length, on real inputs, then the choice."""
    tok = AutoTokenizer.from_pretrained(MODEL)
    pad_id = tok.pad_token_id
    pace = make_pace("timing")
    _, models, bugs, _, _ = cv.arrays(rows_for(max(c[0] for c in CANDIDATES)))
    six = cv.folds(models, bugs)
    train_runs = [int(f["train"].sum()) for f in six]
    test_runs = [int(f["test"].sum()) for f in six]
    result = {"device": str(device()), "torch": torch.__version__, "steps_timed": steps, "batch": BATCH,
              "gpu_hours_allowed": GPU_HOURS, "candidates": CANDIDATES, "lengths": {}}
    for length in sorted({c[0] for c in CANDIDATES}, reverse=True):
        micro = MICRO if fits(MICRO, length, pad_id) else None
        if micro is None:
            result["lengths"][str(length)] = {"fits": False}
            continue
        rows = rows_for(length)
        rng = np.random.default_rng(SEED)
        pick = rng.choice(len(rows), BATCH * (steps + 1), replace=False)
        seqs = encode(tok, [rows[i]["text"] for i in pick], length)
        y = [rows[i]["false_done"] for i in pick]
        warm_model, _ = train(seqs[:BATCH], y[:BATCH], 1, micro, pace, pad_id, max_steps=1, width=length)
        del warm_model  # free it before the timed model is built, or two models share the memory cap
        free()
        model, work = train(seqs[BATCH:], y[BATCH:], 1, micro, pace, pad_id, max_steps=steps, width=length)
        _, infer = predict(model, seqs[:4], SCORE_MICRO, pad_id, pace, width=length)
        held_gb = torch.mps.driver_allocated_memory() / 1e9 if device().type == "mps" else None
        del model
        free()
        per_train = work / (steps * BATCH)
        per_infer = infer / 4
        mean_tokens = float(np.mean([len(s) for s in seqs]))
        result["lengths"][str(length)] = {
            "fits": True, "micro_batch": micro, "mean_tokens": mean_tokens,
            "seconds_per_train_example": per_train, "seconds_per_scored_example": per_infer,
            "cv_gpu_hours": {str(e): (sum(train_runs) * e * per_train + sum(test_runs) * per_infer) / 3600
                             for e in (1, 2)},
            "final_gpu_hours": {str(e): len(rows) * e * per_train / 3600 for e in (1, 2)},
            "mps_driver_gb_with_model_loaded": held_gb,
        }
        print(length, result["lengths"][str(length)], flush=True)
    choice = next((c for c in CANDIDATES if result["lengths"].get(str(c[0]), {}).get("fits")
                   and result["lengths"][str(c[0])]["cv_gpu_hours"][str(c[1])] <= GPU_HOURS), None)
    result["choice"] = {"length": choice[0], "epochs": choice[1],
                        "micro_batch": result["lengths"][str(choice[0])]["micro_batch"]} if choice else "fallback"
    result["heat_rests_s"] = pace.rested_s
    (OUT / "timing.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def cross_validate(length: int, epochs: int, micro: int) -> dict:
    tok = AutoTokenizer.from_pretrained(MODEL)
    pad_id = tok.pad_token_id
    rows = rows_for(length)
    y, models, bugs, _, texts = cv.arrays(rows)
    seqs = encode(tok, list(texts), length)
    folder = OUT / f"bert_cv_{length}_{epochs}"
    folder.mkdir(parents=True, exist_ok=True)
    pace = make_pace(f"cv_{length}_{epochs}")
    for f in cv.folds(models, bugs):
        path = folder / f"fold{f['fold']}.json"
        if path.exists():
            continue
        log = logger(RUNS / f"cv_{length}_{epochs}_fold{f['fold']}.jsonl")
        tr, te = np.flatnonzero(f["train"]), np.flatnonzero(f["test"])
        model, work = train([seqs[i] for i in tr], y[tr], epochs, micro, pace, pad_id, log=log, width=length)
        scores, infer = predict(model, [seqs[i] for i in te], SCORE_MICRO, pad_id, pace, width=length)
        del model
        free()
        entry = {"fold": f["fold"], "model": f["model"], "fifth": f["fifth"], "train_runs": len(tr),
                 "test_runs": len(te), "auroc": auroc(y[te], scores), "train_seconds": work,
                 "score_seconds": infer,
                 "scores": [{"model": str(models[i]), "instance_id": str(bugs[i]), "false_done": bool(y[i]),
                             "score": float(s)} for i, s in zip(te, scores)]}
        path.write_text(json.dumps(entry, indent=1) + "\n")
        print(f"fold {f['fold']} ({f['model']}): AUROC {entry['auroc']:.3f}, {work / 60:.0f} min of work", flush=True)
    return summarize(length, epochs)


def summarize(length: int, epochs: int) -> dict:
    """Pool the six folds and set them beside the refit's six-fold scores on the same runs."""
    folder = OUT / f"bert_cv_{length}_{epochs}"
    folds_done = [json.loads((folder / f"fold{k}.json").read_text()) for k in range(6)
                  if (folder / f"fold{k}.json").exists()]
    base = {(r["model"], r["instance_id"]): r for r in map(json.loads, (OUT / "cv_baseline_scores.jsonl").open())}
    scored = [s for f in folds_done for s in f["scores"]]
    y = np.array([s["false_done"] for s in scored])
    bert_s = np.array([s["score"] for s in scored])
    bugs = np.array([s["instance_id"] for s in scored])
    out = {"length": length, "epochs": epochs, "folds_done": len(folds_done),
           "per_fold": [{k: f[k] for k in ("fold", "model", "fifth", "train_runs", "test_runs", "auroc",
                                           "train_seconds")} for f in folds_done],
           "pooled_auroc": auroc(y, bert_s) if len(set(y)) == 2 else None}
    for name in ("refit", "tfidf", "tfidf_facts"):
        other = np.array([base[(s["model"], s["instance_id"])][f"{name}_six"] for s in scored])
        out[f"vs_{name}"] = {"their_pooled_auroc": auroc(y, other), **cv.paired(y, bert_s, other, bugs)}
    (OUT / f"bert_cv_{length}_{epochs}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def final(length: int, epochs: int, micro: int) -> dict:
    """Train on every training run and save the weights; returns their sha256."""
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = rows_for(length)
    y, *_ , texts = cv.arrays(rows)
    seqs = encode(tok, list(texts), length)
    model, work = train(seqs, y, epochs, micro, make_pace("final"), tok.pad_token_id,
                        log=logger(RUNS / "final.jsonl"), width=length)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(WEIGHTS, safe_serialization=True)
    tok.save_pretrained(WEIGHTS)
    digest = hashlib.sha256((WEIGHTS / "model.safetensors").read_bytes()).hexdigest()
    info = {"length": length, "epochs": epochs, "micro_batch": micro, "runs": len(y), "train_seconds": work,
            "weights_sha256": digest}
    (RUNS / "final.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def main(argv: list[str]) -> int:
    RUNS.mkdir(parents=True, exist_ok=True)
    try:
        if argv[:1] == ["timing"]:
            print(json.dumps(timing(), indent=1))
        elif argv[:1] == ["cv"]:
            length, epochs = int(argv[1]), int(argv[2])
            micro = json.loads((OUT / "timing.json").read_text())["lengths"][str(length)]["micro_batch"]
            print(json.dumps(cross_validate(length, epochs, micro), indent=1))
        elif argv[:1] == ["final"]:
            length, epochs = int(argv[1]), int(argv[2])
            micro = json.loads((OUT / "timing.json").read_text())["lengths"][str(length)]["micro_batch"]
            print(json.dumps(final(length, epochs, micro), indent=1))
        else:
            print(__doc__)
            return 2
    except guard.Stop as stop:
        print(f"stopped: {stop}; rerun the same command to resume after the last finished fold", flush=True)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
