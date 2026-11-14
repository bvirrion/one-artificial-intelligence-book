"""Exercise 7: a one-run audit with 200 planted canaries, each included by a coin flip: how many
of the 20 most and 20 least likely-looking canaries does the attack place right, and what
epsilon does that show? Canaries are eight-digit codes in the secrets' sentence."""
import math
import random

import _path  # noqa: F401
import torch
from lab import privacy_attacks as pa
from lab.dp import private_records
from project import BATCH, LR, SECRETS
from scipy import optimize, stats

rng = random.Random(15)
CANARIES = [(100 + i, f"{rng.randrange(10**8):08d}") for i in range(1, 201)]
IN = [rng.random() < 0.5 for _ in CANARIES]
planted = [(r, c, 1) for (r, c), i in zip(CANARIES, IN, strict=True) if i]
texts = [pa.secret_text(r, c) for r, c in CANARIES]


def shown(right, guesses):
    """The largest eps with P[Binomial(guesses, e^eps / (1 + e^eps)) >= right] <= 0.05."""
    def tail(eps):
        return stats.binom.sf(right - 1, guesses, math.exp(eps) / (1 + math.exp(eps))) - 0.05
    return 0.0 if tail(0.0) > 0 else optimize.brentq(tail, 0.0, 20.0)


for sigma in (0.0, 4.0):
    model, tok = private_records(sigma, lr=LR, batch=BATCH, secrets=SECRETS + planted)
    loss = pa.seq_losses(model, tok, texts)
    order = torch.argsort(loss).tolist()
    right = sum(IN[i] for i in order[:20]) + sum(not IN[i] for i in order[-20:])
    inside = torch.tensor(IN)
    print(f"noise {sigma}: canary AUC {pa.auc(-loss[inside], -loss[~inside]):.3f};"
          f" {right} of 40 guesses right; epsilon at least {shown(right, 40):.2f}")
