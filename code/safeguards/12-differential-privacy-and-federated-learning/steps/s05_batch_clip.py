import copy
from statistics import NormalDist

import torch
import torch.nn.functional as F
from digits import TRAIN, X, Y, net
from lab.dp import clip_and_sum, dp_step, per_example_grads
from lab.privacy_attacks import auc, tpr_at_fpr

CLIP, SIGMA, LR, TRIALS = 1.0, 1.0, 1.0, 1000
start = net()
x, y = X[TRAIN[:63]], Y[TRAIN[:63]]
odd_x, odd_y = X[TRAIN[63:64]] * 50, (Y[TRAIN[63:64]] + 5) % 10  # too bright, mislabelled
grads = per_example_grads(start, F.cross_entropy, odd_x, odd_y)
direction = clip_and_sum(grads, CLIP)[0]  # the odd digit's clipped gradient


def scores(xs, ys, where, seed):
    """The attacker's score per trial: how far the step moved against `direction`."""
    out, g = [], torch.Generator().manual_seed(seed)
    before = {k: p.detach() for k, p in start.named_parameters()}
    for _ in range(TRIALS):
        model = copy.deepcopy(start)
        dp_step(model, F.cross_entropy, xs, ys, CLIP, SIGMA, LR, g, 64, where)
        moved = {k: p.detach() - before[k] for k, p in model.named_parameters()}
        out.append(-sum(float((moved[k] * direction[k]).sum()) for k in moved))
    return torch.tensor(out)


best = NormalDist().cdf(NormalDist().inv_cdf(0.01) + 1 / SIGMA)  # see the text
print(f"sigma {SIGMA}: at 1% false positives no test can exceed {best:.1%}")
for where in ("example", "batch"):
    with_it = scores(torch.cat([x, odd_x]), torch.cat([y, odd_y]), where, 1)
    without = scores(x, y, where, 2)
    print(f"clipped per {where:<7}: AUC {auc(with_it, without):.3f}; the digit spotted"
          f" in {tpr_at_fpr(with_it, without, 0.01):.1%} at 1% false positives")
