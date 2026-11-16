"""Leakage measured directly: a linear probe (logistic regression) asked to tell the five
training speakers apart from the bottleneck alone, its mean and spread over time, on new
utterances. Chance is 20 %."""

import numpy as np
import torch
import vc
from lab import speech
from sklearn.linear_model import LogisticRegression

NAMES = [s.name for s in speech.TRAIN_SPEAKERS]


def codes(model, seed, n):
    """(features, labels): the mean and standard deviation over time of the bottleneck, or of
    the 40 bands themselves when model is None."""
    x, y = [], []
    for i in range(n):
        for k, name in enumerate(NAMES):
            f = vc.mel(speech.utterance(seed + i, name))
            with torch.no_grad():
                c = f.T if model is None else model.content(f[None])[0]
            x.append(torch.cat([c.mean(1), c.std(1)]).numpy())
            y.append(k)
    return np.array(x), np.array(y)


if __name__ == "__main__":
    print("width   probe accuracy on 200 new utterances")
    for width in (1, 2, 4, 8, 16, None):
        model = None if width is None else vc.converter(width)[0]
        probe = LogisticRegression(max_iter=2000).fit(*codes(model, 90_000, 60))
        x, y = codes(model, 95_000, 40)
        name = "frames" if width is None else f"{width:5d}"
        print(f"{name:>5}   {100 * probe.score(x, y):5.1f}%")
