"""Train or compute one of chapter 22's runs: harness_run.py KIND OPTIONS_JSON STEM."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.retrieval import ExactIndex, embed_paragraphs, first_sentence_task, load_vectors
from lab.runcache import atomic_json, atomic_save, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoder import IGNORE, MASK, SEP, bidirectional, mask_tokens, mlm_loss  # noqa: E402
from harness import mlm_weights  # noqa: E402

kind, options, stem = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
corpus, out = load_corpus(), cache_dir() / stem
T = 64


def fill_accuracy(model, rate, mask_id, seed, n=256):
    """Accuracy and loss on the chosen positions of n fixed validation windows, corrupted at rate."""
    g = torch.Generator().manual_seed(seed)
    x, _ = batch(corpus.val, T, n, g)
    inputs, labels = mask_tokens(x, rate, g, mask_id)
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(inputs[i : i + 64]) for i in range(0, n, 64)])
    model.train()
    chosen = labels != IGNORE
    loss = F.cross_entropy(logits[chosen], labels[chosen]).item()
    return (logits[chosen].argmax(-1) == labels[chosen]).float().mean().item(), loss


def encoder_from(state=None):
    model = bidirectional(base_model("base")[0])
    if state is not None:
        model.load_state_dict(state)
    return model


if kind == "mlm":
    model = encoder_from()
    mask_id = MASK if options["mask_id"] is None else options["mask_id"]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g, curve, start = torch.Generator().manual_seed(2), [], time.perf_counter()
    for step in range(1, options["steps"] + 1):
        x, _ = batch(corpus.train, T, 16, g)
        inputs, labels = mask_tokens(x, options["rate"], g, mask_id)
        if options["loss"] == "all":
            labels = x  # every position scored, the unchanged ones included
        loss = mlm_loss(model, inputs, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0 or step == 1:
            curve.append([step, loss.item(), *fill_accuracy(model, 0.15, mask_id, seed=5)])
    record = {**options, "seconds": time.perf_counter() - start, "curve": curve,
              "acc15": fill_accuracy(model, 0.15, mask_id, seed=6), "acc_own": fill_accuracy(model, options["rate"],
                                                                                           mask_id, seed=6)}
    atomic_save(model.state_dict(), out.with_suffix(".pt"))
    atomic_json(record, out.with_suffix(".json"))

if kind in ("rerank", "embed"):
    tok = corpus.tok
    queries, answers, _ = first_sentence_task()
    first = [tok.encode(a)[:T] for a in answers]

if kind == "embed":
    if options["model"] == "base":
        model = base_model("base")[0]
    else:
        model = encoder_from(mlm_weights())
    model.eval()
    vectors = []
    with torch.no_grad():
        for i in range(0, len(first), 64):
            chunk = first[i : i + 64]
            n = max(len(c) for c in chunk)
            ids = torch.tensor([c + [SEP] * (n - len(c)) for c in chunk])
            keep = torch.tensor([[1.0] * len(c) + [0.0] * (n - len(c)) for c in chunk])[..., None]
            feats = model.features(ids)
            vectors.append((feats * keep).sum(1) / keep.sum(1))
    vectors = F.normalize(torch.cat(vectors), dim=-1)
    atomic_save(vectors, out.with_suffix(".pt"))

if kind == "rerank":
    rows = np.arange(0, len(queries), 7)
    report = rows[0::2]
    train = np.array([i for i in range(len(queries)) if i % 7])
    vectors = load_vectors()
    x = embed_paragraphs(answers, vectors, a=1e-4)
    index = ExactIndex().build(x)

    def candidates(ids):
        q = embed_paragraphs([queries[i] for i in ids], vectors, a=1e-4)
        return np.concatenate([index.search(q[j : j + 512], 20) for j in range(0, len(ids), 512)])

    def pair(i, j):
        q = tok.encode(queries[i])[:20]
        ids = (q + [SEP] + tok.encode(answers[j]))[:T]
        return ids + [SEP] * (T - len(ids))

    class Reranker(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder_from(mlm_weights())
            self.score = torch.nn.Linear(self.encoder.cfg.d, 1)

        def forward(self, ids):
            return self.score(self.encoder.features(ids).mean(1)).squeeze(-1)

    torch.manual_seed(1)
    model = Reranker()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    g = np.random.default_rng(2)
    train_cands = candidates(train)
    curve, start = [], time.perf_counter()
    for step in range(1, options["steps"] + 1):
        groups = []
        for k in g.choice(len(train), 2, replace=False):
            i = train[k]
            hard = [j for j in train_cands[k] if j != i][:4]
            easy = g.choice(len(answers), 3, replace=False).tolist()
            groups += [pair(i, j) for j in [i, *hard, *easy]]  # the true answer first
        scores = model(torch.tensor(groups)).view(2, 8)
        loss = F.cross_entropy(scores, torch.zeros(2, dtype=torch.long))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            curve.append([step, loss.item()])
    seconds = time.perf_counter() - start
    model.eval()
    cands = candidates(report)
    reranked, start = [], time.perf_counter()
    with torch.no_grad():
        for i, row in zip(report, cands, strict=True):
            s = model(torch.tensor([pair(i, j) for j in row]))
            reranked.append(row[torch.argsort(-s).numpy()].tolist())
    score_seconds = time.perf_counter() - start
    atomic_save(model.state_dict(), out.with_suffix(".pt"))
    atomic_json({**options, "seconds": seconds, "curve": curve, "report": report.tolist(), "vector": cands.tolist(),
                 "reranked": reranked, "score_seconds": score_seconds, "pairs": int(cands.size)},
                out.with_suffix(".json"))
