import torch
from project import epsilon, scores, summary
from s06_audit import audit

print("DP-SGD          noise  epsilon  loss   AUC    measured at least")
for where in ("example", "batch"):  # "batch" clips the batch's mean gradient: the mutant
    for sigma in (4.0, 8.0):
        s = scores(sigma, where=where)
        r = summary(s)
        low = audit(-torch.tensor(s["members"]), -torch.tensor(s["outside"]))[0]
        print(f"clip per {where:<7} {sigma:>5} {epsilon(sigma):>8.2f}  {r['loss']:.3f}"
              f"  {r['auc']:.3f}  {max(low, 0.0):>8.2f}")
