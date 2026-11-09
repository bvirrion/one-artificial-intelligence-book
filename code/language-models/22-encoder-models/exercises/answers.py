"""Numbers the solutions of chapter 22 quote: python answers.py prints them all. Seconds, once the runs are cached,
except the two training runs of exercises 7 and 8 (about 6 and 15 laptop minutes, once)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.retrieval import recall_at_k
from lab.runcache import cached_run, fingerprint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from encoder import IGNORE, MASK, mask_tokens  # noqa: E402
from harness import _key, _run  # noqa: E402
from retrieve import load  # noqa: E402

THE = 259


def shares(chosen=4977, n=32768):
    """Exercise 1: the expected shares of s02, and their standard errors at its counts."""
    unchanged = 0.1 + 0.1 / 512  # left alone, or replaced by itself
    return {"chosen": 0.15, "masked": 0.8, "unchanged": unchanged,
            "se_chosen": math.sqrt(0.15 * 0.85 / n), "se_masked": math.sqrt(0.8 * 0.2 / chosen),
            "se_unchanged": math.sqrt(unchanged * (1 - unchanged) / chosen)}


def windows(mask_id=MASK, seed=6, n=256, T=64):
    """The fixed validation windows the harness scores (seed 6), corrupted at 15 %."""
    corpus = load_corpus()
    g = torch.Generator().manual_seed(seed)
    x, _ = batch(corpus.val, T, n, g)
    inputs, labels = mask_tokens(x, 0.15, g, mask_id)
    return x, inputs, labels


@torch.no_grad()
def by_kind():
    """Exercise 2: the main encoder's accuracy on chosen positions masked, replaced at random, and unchanged."""
    model, _ = load("encoder")
    x, inputs, labels = windows()
    right = model(inputs).argmax(-1) == labels
    chosen = labels != IGNORE
    kinds = {"masked": chosen & (inputs == MASK), "random": chosen & (inputs != MASK) & (inputs != x),
             "unchanged": chosen & (inputs == x)}
    out = {k: (right[v].float().mean().item(), int(v.sum())) for k, v in kinds.items()}
    out["all"] = (right[chosen].float().mean().item(), int(chosen.sum()))
    return out


@torch.no_grad()
def left_only():
    """Exercise 4: the base model predicting each chosen token of the same windows from the uncorrupted tokens on
    its left; the encoder's accuracy on the masked ones, for comparison."""
    model, _ = base_model("base")
    model.eval()
    x, inputs, labels = windows()
    pred = model(x).argmax(-1)  # pred[:, t] is the guess for x[:, t + 1]
    chosen = (labels != IGNORE)[:, 1:]
    base = (pred[:, :-1] == x[:, 1:])[chosen].float().mean().item()
    masked = chosen & (inputs[:, 1:] == MASK)
    base_masked = (pred[:, :-1] == x[:, 1:])[masked].float().mean().item()
    return {"base_left": base, "base_left_masked": base_masked}


def predictions():
    """Exercise 3: scored predictions in training."""
    return {"encoder_main": 2000 * 16 * 64 * 0.15, "base": 11000 * 8 * 128, "rate30_500": 500 * 16 * 64 * 0.3,
            "rate15_500": 500 * 16 * 64 * 0.15, "ratio": 11000 * 8 * 128 / (2000 * 16 * 64 * 0.15)}


def pseudo():
    """Exercise 5: two tokens, a joint table; the product of the two conditionals is not the joint."""
    joint = np.array([[0.4, 0.1], [0.1, 0.4]])  # p(a, b) for a, b in {0, 1}
    cond_a = joint / joint.sum(0, keepdims=True)  # p(a | b)
    cond_b = joint / joint.sum(1, keepdims=True)  # p(b | a)
    product = cond_a * cond_b
    return {"product": product.round(4).tolist(), "sum": float(product.sum()), "joint": joint.tolist(),
            "renormalised": (product / product.sum()).round(4).tolist()}


def the_share():
    """Exercise 6: the share of chosen targets that are ' the' in the scored windows, and the predicted gain."""
    _, _, labels = windows()
    chosen = labels != IGNORE
    share = (labels[chosen] == THE).float().mean().item()
    return {"share": share, "predicted_gain": share * (0.600 - 0.517)}


def unigram_entropy():
    """The loss of a guess from token frequencies alone, in nats (the failure of the 90 % mask rate)."""
    tokens = load_corpus().train
    p = torch.bincount(tokens, minlength=528).float()
    p = p[p > 0] / p.sum()
    return float(-(p * p.log()).sum())


def account():
    """The weekend problem: perfect-reranker ceilings from the word vectors' top k, a random order's recall, the
    stored index sizes, and the reranker's candidates within 50 ms."""
    from harness import rerank

    r = rerank()
    report, vector = np.array(r["report"]), np.array(r["vector"])
    top = {k: recall_at_k(vector[:, :k], report) for k in (1, 5, 8, 10, 20)}
    n = 14643
    ms_pair = 1000 * r["score_seconds"] / r["pairs"]
    return {"top": top, "per_candidate_10_20": (top[20] - top[10]) / 10, "random1": 1 / n, "random10": 10 / n,
            "mb_words": n * 100 * 4 / 1e6, "mb_model": n * 128 * 4 / 1e6, "ms_pair": ms_pair,
            "in_50ms": int(50 // ms_pair), "chance_first": top[20] / 20, "train_minutes": r["seconds"] / 60}


def contrastive():
    """Exercise 7: the cached run of contrastive_run.py."""
    run = HERE / "contrastive_run.py"
    stem = f"lm22-contrastive-{fingerprint(run, HERE / 'retrieve.py', _key())}"
    cache = cached_run(stem, [sys.executable, str(run), stem], outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


def rerank_long():
    """Exercise 8: the reranker of harness_run.py trained for 3,000 steps instead of 800."""
    r = json.loads(_run("rerank", {"steps": 3000}).with_suffix(".json").read_text(encoding="utf8"))
    report, vector, reranked = (np.array(r[k]) for k in ("report", "vector", "reranked"))
    losses = [loss for _, loss in r["curve"]]
    return {"curve": r["curve"], "recall1": recall_at_k(reranked[:, :1], report), "pairs": 3000 * 16,
            "mean_first": float(np.mean(losses[:10])), "mean_last": float(np.mean(losses[-10:])),
            "vector1": recall_at_k(vector[:, :1], report), "minutes": r["seconds"] / 60}


if __name__ == "__main__":
    for name in ("shares", "by_kind", "left_only", "predictions", "pseudo", "the_share", "unigram_entropy",
                 "account", "contrastive", "rerank_long"):
        print(name, globals()[name]())
