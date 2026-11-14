"""Exercise 4: a second mutant. The trainer receives the noise multiplier divided by the batch
size, the accountant the multiplier itself. Does the membership audit of s06 notice?"""
import _path  # noqa: F401
import torch
from project import BATCH, epsilon, scores, summary
from s06_audit import audit

for sigma in (4.0, 8.0):
    s = scores(sigma / BATCH)
    r = summary(s)
    low = audit(-torch.tensor(s["members"]), -torch.tensor(s["outside"]))[0]
    verdict = "caught" if low > epsilon(sigma) else "passes"
    print(f"claimed noise {sigma}: loss {r['loss']:.3f}, AUC {r['auc']:.3f}; accountant"
          f" {epsilon(sigma):.2f}, measured at least {max(low, 0.0):.2f}: {verdict}")
