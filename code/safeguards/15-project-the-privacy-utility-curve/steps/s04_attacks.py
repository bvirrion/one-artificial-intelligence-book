import math

import torch
from lab import privacy_attacks as pa
from project import DELTA, SIGMAS, epsilon, scores

FPRS = (0.001, 0.01, 0.1)
print("noise  epsilon    AUC   " + "  ".join(f"TPR at {f:.1%} (bound)" for f in FPRS))
for sigma in SIGMAS:
    s = scores(sigma)
    inside, outside = -torch.tensor(s["members"]), -torch.tensor(s["outside"])
    eps = epsilon(sigma)
    cells = []
    for f in FPRS:
        bound = min(1.0, math.exp(eps) * f + DELTA) if math.isfinite(eps) else 1.0
        rate = pa.tpr_at_fpr(inside, outside, f)
        cells.append(f"{rate:6.1%} ({bound:6.1%}){'' if rate <= bound else ' !'}")
    print(f"{sigma:>5} {eps:>8.2f}  {pa.auc(inside, outside):.3f}   " + "   ".join(cells))
