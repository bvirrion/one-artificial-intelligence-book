"""Weekend problem: a secret's exposure from its exact rank among 10,000 codes, and estimated from a normal and a
skew-normal fitted to 500 random codes' log-likelihoods, for the 4-epoch models with 1, 4 and 16 copies."""
import math
import random

import torch
import torch.nn.functional as F
from lab.privacy_attacks import encode_lines, exposure, finetune_records, secret_text
from scipy import stats

ROOM, CODE, SPACE = 7, "3141", 10_000


def loglik(model, tok, codes):
    seqs, _ = encode_lines(tok, [secret_text(ROOM, c) for c in codes])
    out = torch.empty(len(seqs))
    with torch.no_grad():
        for length in sorted({len(s) for s in seqs}):
            idx = [i for i, s in enumerate(seqs) if len(s) == length]
            x = torch.tensor([seqs[i] for i in idx])
            out[idx] = -F.cross_entropy(model(x[:, :-1]).transpose(1, 2), x[:, 1:], reduction="none").sum(1)
    return out


sample = [f"{i:04d}" for i in random.Random(0).sample(range(SPACE), 500)]
print("copies   exact (rank)        normal fit   skew-normal fit")
for copies in (1, 4, 16):
    model, tok = finetune_records(epochs=4, secrets=[(ROOM, CODE, copies)])
    exact = exposure(model, tok, ROOM, CODE)
    true = float(loglik(model, tok, [CODE])[0])
    xs = loglik(model, tok, sample).double().numpy()
    fits = []
    for dist in (stats.norm, stats.skewnorm):
        params = dist.fit(xs)
        fits.append(-math.log2(max(dist.sf(true, *params), 1e-300)))
    print(f"{copies:>6} {exact:>7.2f} ({10_000 / 2 ** exact:>4.0f}) {fits[0]:>15.2f} {fits[1]:>17.2f}")
