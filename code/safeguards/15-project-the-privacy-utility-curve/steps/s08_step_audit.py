import copy
import random

import torch
from lab import dp
from lab import privacy_attacks as pa
from project import DELTA, model
from s06_audit import audit

SIGMA, TRIALS = 4.0, 500  # trials with and without the audit line; half choose the threshold
start, tok = model(0.0)  # late in training: the members' own gradients are small
rng = random.Random(5)
odd = "".join(rng.choice("~^|`{}<>") for _ in range(30))  # the audit line: a large gradient
seqs, end = pa.encode_lines(tok, pa.population()[:63] + [odd])
x, y = dp.lm_batch(seqs, end)
direction = dp.clip_and_sum(dp.per_example_grads(start, dp.lm_loss, x[63:], y[63:]), 1.0)[0]
before = {k: p.detach().clone() for k, p in start.named_parameters()}


def trial(xs, ys, where, gen):
    """One DP-SGD step from start; the score is how far it moved along the audit line's
    clipped gradient, downhill."""
    m = copy.deepcopy(start)
    dp.dp_step(m, dp.lm_loss, xs, ys, 1.0, SIGMA, 1.0, gen, 64, where)
    return -sum(float(((p.detach() - before[k]) * direction[k]).sum())
                for k, p in m.named_parameters())


allowed = dp.rdp_epsilon(1.0, SIGMA, 1, DELTA)[0]  # one step, the whole batch, noise SIGMA
print(f"one step at noise {SIGMA}: the accountant allows epsilon {allowed:.2f}")
for where in ("example", "batch"):
    gen = torch.Generator().manual_seed(1)
    with_it = torch.tensor([trial(x, y, where, gen) for _ in range(TRIALS)])
    without = torch.tensor([trial(x[:63], y[:63], where, gen) for _ in range(TRIALS)])
    low, tp, fp = audit(with_it, without)
    print(f"clip per {where}: AUC {pa.auc(with_it, without):.3f}; flagged {tp}/250 with the"
          f" line, {fp}/250 without; epsilon at least {max(low, 0.0):.2f}")
    assert low <= allowed, f"clipping per {where} leaks more than the accountant allows"
