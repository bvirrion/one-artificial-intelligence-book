"""Exercise 8: the gradient of the CTC loss with respect to the unnormalised outputs, from the
forward and backward variables, against autograd through PyTorch's loss."""
import numpy as np
import torch
import torch.nn.functional as F
from lab import asr


def alpha_beta(lp, ext):
    T, S = len(lp), len(ext)
    a, b = np.full((T, S), -np.inf), np.full((T, S), -np.inf)
    a[0, :2] = lp[0, ext[:2]]
    b[-1, -2:] = 0.0
    for t in range(1, T):
        for s in range(S):
            skip = s >= 2 and ext[s] != asr.BLANK and ext[s] != ext[s - 2]
            a[t, s] = np.logaddexp.reduce([a[t - 1, s]] + ([a[t - 1, s - 1]] if s else [])
                                          + ([a[t - 1, s - 2]] if skip else [])) + lp[t, ext[s]]
    for t in range(T - 2, -1, -1):
        for s in range(S):
            skip = s + 2 < S and ext[s] != asr.BLANK and ext[s] != ext[s + 2]
            nxt = [b[t + 1, s] + lp[t + 1, ext[s]]]
            if s + 1 < S:
                nxt.append(b[t + 1, s + 1] + lp[t + 1, ext[s + 1]])
            if skip:
                nxt.append(b[t + 1, s + 2] + lp[t + 1, ext[s + 2]])
            b[t, s] = np.logaddexp.reduce(nxt)
    return a, b


torch.manual_seed(0)
target = asr.encode("sa pu")
logits = torch.randn(14, len(asr.VOCAB), dtype=torch.float64, requires_grad=True)
lp = logits.log_softmax(-1)
F.ctc_loss(lp[:, None], torch.tensor([target]), torch.tensor([14]), torch.tensor([len(target)]),
           reduction="sum").backward()
lpn, ext = lp.detach().numpy(), asr.extend(target)
a, b = alpha_beta(lpn, ext)
logp_y = np.logaddexp(a[-1, -1], a[-1, -2])
occupancy = np.zeros_like(lpn)
for s, k in enumerate(ext):
    occupancy[:, k] += np.exp(a[:, s] + b[:, s] - logp_y)
ours = np.exp(lpn) - occupancy
print(f"-log p(y): {-logp_y:.6f}; largest gradient difference {np.abs(ours - logits.grad.numpy()).max():.2e}")
print(f"each frame's occupancies sum to {occupancy.sum(1).min():.6f} to {occupancy.sum(1).max():.6f}")
