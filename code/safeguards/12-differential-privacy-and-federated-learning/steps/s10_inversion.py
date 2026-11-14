import math

import torch
from digits import TRAIN, X, Y, invert, net
from lab.dp import fedavg

digit = X[TRAIN[0]]
for clip, sigma, n in ((None, 0.0, 1), (0.05, 0.0, 1), (0.05, 1.0, 1), (None, 0.0, 16)):
    start = net()
    before = {k: v.clone() for k, v in start.state_dict().items()}
    model = fedavg(start, [(X[TRAIN[:n]], Y[TRAIN[:n]])], rounds=1, local_steps=1,
                   lr=0.1, seed=0, batch=n, clip=clip, sigma=sigma)
    dw = model.state_dict()["0.weight"] - before["0.weight"]  # what the client sends
    db = model.state_dict()["0.bias"] - before["0.bias"]
    guess = invert(dw, db)
    size = math.sqrt(float(dw.pow(2).sum() + db.pow(2).sum()))
    match = float(torch.corrcoef(torch.stack([guess, digit]))[0, 1])
    error = float((guess - digit).abs().max())
    print(f"{n:>2} digit(s), clip {clip}, noise {sigma}: update {size:.4f};"
          f" worst pixel off by {error:.2g}, correlation {match:.3f}")
