"""Exercise 5: s07's training at a learning rate of 3, with four clipping thresholds and none."""
import torch
from rnn_steps import load

names = load("s07_clip", "\ntorch.manual_seed(0)\nmodel")
CharModel, chars, train = names["CharModel"], names["chars"], names["train"]
source = names["clip"]
for max_norm in (None, 0.25, 1.0, 5.0, 25.0):
    names["clip"] = (lambda params, max_norm: source(params, float("inf"))) if max_norm is None else \
        (lambda params, max_norm, m=max_norm: source(params, m))
    torch.manual_seed(0)
    model = CharModel(len(chars))
    print(f"threshold {max_norm}:")
    norms = sorted(train(model, report=500))
    print(f"  median gradient norm {norms[len(norms) // 2]:.2f}, largest {norms[-1]:.1e}")
