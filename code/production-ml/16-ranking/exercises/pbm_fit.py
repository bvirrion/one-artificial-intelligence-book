"""A position-based click model fitted to the logged clicks alone: no randomised requests."""
import numpy as np
import rkit as K
import torch

torch.manual_seed(0)
mean, std = K.flat(K.x).mean(axis=0), K.flat(K.x).std(axis=0)
feats = torch.tensor((K.x[:, :K.PAGE] - mean) / std, dtype=torch.float32)
clicked = torch.tensor(K.click, dtype=torch.float32)
w = torch.zeros(len(K.NAMES), requires_grad=True)
b = torch.zeros(1, requires_grad=True)
phi = torch.zeros(K.PAGE - 1, requires_grad=True)  # examination of positions 2 to 10 is sigmoid(phi); position 1's is 1
opt = torch.optim.Adam([w, b, phi], lr=0.05)
for _ in range(1_000):
    theta = torch.cat([torch.ones(1), torch.sigmoid(phi)])
    p = (theta[None, :] * torch.sigmoid(feats @ w + b)).clamp(1e-6, 1 - 1e-6)  # click = examined and attracted
    loss = -(clicked * p.log() + (1 - clicked) * (1 - p).log()).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
theta = torch.cat([torch.ones(1), torch.sigmoid(phi)]).detach().numpy()
print("position         " + " ".join(f"{k:>6d}" for k in range(1, K.PAGE + 1)))
print("click model      " + " ".join(f"{t:6.3f}" for t in theta))
print("swap experiment  " + " ".join(f"{t:6.3f}" for t in K.propensity))
print("truth            " + " ".join(f"{t:6.3f}" for t in K.examination(np.arange(K.PAGE))))
appeal = ((K.test_x - mean) / std) @ w.detach().numpy()
print(f"nDCG at 10: the click model's appeal {K.ndcg(appeal):.4f}, IPW with the swap estimate "
      f"{K.ndcg(K.scored(K.ipw())):.4f}")
K.propensity = theta
print(f"            IPW with the click model's examination {K.ndcg(K.scored(K.ipw())):.4f}")
