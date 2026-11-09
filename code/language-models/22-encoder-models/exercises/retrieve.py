"""Chapter 5's retrieval task with a transformer's vectors: a text's vector by pooling, with no padding."""
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.retrieval import ExactIndex, first_sentence_task, recall_at_k
from lab.runcache import cached_run, fingerprint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from encoder import bidirectional  # noqa: E402
from harness import _key, mlm_weights  # noqa: E402

QUERIES, ANSWERS, _ = first_sentence_task()
REPORT = np.arange(0, len(QUERIES), 7)[0::2]  # chapter 5's 1,046 report queries


def load(name):
    """"encoder" (the main run's weights) or "base" (the causal base model), for reading."""
    model, tok = base_model("base")
    if name == "encoder":
        model = bidirectional(model)
        model.load_state_dict(mlm_weights())
    return model.eval(), tok


@torch.no_grad()
def vectors(model, tok, texts, pool="mean", T=64):
    """Unit vectors of texts' first T tokens: their last features' mean, or the first's.
    Texts of one length are read together, so no text is padded."""
    ids = [tok.encode(t)[:T] for t in texts]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = [None] * len(ids)
    for _, same in groupby(order, key=lambda i: len(ids[i])):
        same = list(same)
        for j in range(0, len(same), 64):
            part = same[j : j + 64]
            feats = model.features(torch.tensor([ids[i] for i in part]))
            pooled = feats[:, 0] if pool == "first" else feats.mean(1)
            for i, row in zip(part, pooled, strict=True):
                out[i] = row
    return F.normalize(torch.stack(out), dim=-1)


def answer_vectors(name, pool="mean") -> np.ndarray:
    """The answers' vectors for a model and a pooling, once (a cached pool_run.py)."""
    run = HERE / "pool_run.py"
    stem = f"lm22-pool-{name}-{pool}-{fingerprint(run, HERE / 'retrieve.py', _key())}"
    cache = cached_run(stem, [sys.executable, str(run), name, pool, stem], outputs=(".pt",))
    return torch.load(cache / f"{stem}.pt", weights_only=True).numpy()


def recall(answer_x, query_x, k=10):
    """Recall at 1 and at k of the report queries, by exact search."""
    found = ExactIndex().build(answer_x).search(query_x, k)
    return recall_at_k(found[:, :1], REPORT), recall_at_k(found, REPORT)
