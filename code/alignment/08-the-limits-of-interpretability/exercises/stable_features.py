"""Exercise 8: which of chapter 6's features have a partner in the seed-2 dictionary? Their
firing rate and how often their top twenty contexts end on one token, for features matched
above 0.9, between 0.5 and 0.9, and below 0.5."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from dicts import SITE, dictionary  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402
from lab.interp import collect  # noqa: E402

one, two = dictionary(seed=1), dictionary(seed=2)
cos = (F.normalize(one.W_dec, dim=1) @ F.normalize(two.W_dec, dim=1).T).detach()
rows, cols = linear_sum_assignment(cos.numpy(), maximize=True)
matched = cos[rows, cols]
acts, ids = collect(base_model("base")[0].eval(), load_corpus("base").val, SITE, 256, seed=1)
codes, tokens = one.encode(acts).detach(), ids.flatten()
rate = (codes > 0).float().mean(0)
single = torch.zeros(1024)
for j in range(1024):
    top = tokens[codes[:, j].topk(20).indices]
    single[j] = (top == top.mode().values).float().mean()
print("partner cosine   features   firing rate (median)   top-20 share on one token (mean)")
for lo, hi in ((0.9, 1.01), (0.5, 0.9), (-1.0, 0.5)):
    sel = (matched >= lo) & (matched < hi)
    print(f"{max(lo, 0):.1f} to {min(hi, 1):.1f}   {int(sel.sum()):12d}   {rate[sel].median():20.4f}"
          f"   {single[sel].mean():32.2f}")
