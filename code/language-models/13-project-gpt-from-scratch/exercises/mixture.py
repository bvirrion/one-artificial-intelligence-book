"""Exercise 8: half the base model's probability of each next token plus half back-off's, on all of validation."""
import numpy as np
import torch
from lab.base_model import base_model
from lab.baseline import _backoff, _counts
from lab.corpus import load_corpus

corpus = load_corpus("base")
model, _ = base_model("base")
val, T = corpus.val, 128
n = (len(val) - 1) // T
p_model = np.zeros(len(val))  # p_model[j]: the model's probability of val[j], from the window that predicts it
with torch.no_grad():
    for i in range(0, n, 32):
        rows = range(i, min(i + 32, n))
        x = torch.stack([val[r * T : r * T + T] for r in rows])
        y = torch.stack([val[r * T + 1 : r * T + T + 1] for r in rows])
        p = model(x).softmax(-1).gather(-1, y[..., None])[..., 0]
        for k, r in enumerate(rows):
            p_model[r * T + 1 : r * T + T + 1] = p[k].numpy()
train, score = np.asarray(corpus.train), np.asarray(val)
p_backoff = np.zeros(len(val))
p_backoff[5:] = _backoff([_counts(train, score, m, 528) for m in range(1, 7)], 100, 528)
scored = slice(5, n * T + 1)  # tokens both models predict
for name, p in (("base", p_model), ("back-off", p_backoff), ("half and half", (p_model + p_backoff) / 2)):
    print(f"{name:14s} {-np.log(p[scored]).mean():.4f} nats per token on {n * T + 1 - 5:,} tokens")
for w in (0.6, 0.7, 0.8):
    print(f"weight {w} on the model: {-np.log(w * p_model[scored] + (1 - w) * p_backoff[scored]).mean():.4f}")
