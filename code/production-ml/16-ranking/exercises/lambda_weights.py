"""LambdaRank by hand: RankNet's pairs, each weighted by the change in nDCG of swapping it."""
import rkit as K
import torch
import torch.nn as nn
import torch.nn.functional as F

mean, std = K.flat(K.x).mean(axis=0), K.flat(K.x).std(axis=0)
feats = torch.tensor((K.x[:, :K.PAGE] - mean) / std, dtype=torch.float32)
clicked = torch.tensor(K.click)
pairs = clicked[:, :, None] & ~clicked[:, None, :]
gains = clicked.float()
ideal = (-torch.sort(-gains, dim=1).values / torch.log2(torch.arange(2, K.PAGE + 2).float())).sum(1)
ideal = ideal.clamp(min=1e-9)[:, None, None]


def train(weighted, epochs=300, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(len(K.NAMES), 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(epochs):
        s = net(feats).squeeze(-1)
        loss_ij = F.softplus(-(s[:, :, None] - s[:, None, :]))
        if weighted:
            with torch.no_grad():  # each slot's rank under the current scores, and |delta nDCG| of a swap
                rank = torch.argsort(torch.argsort(-s, dim=1), dim=1).float()
                disc = 1 / torch.log2(rank + 2)
                delta = (gains[:, :, None] - gains[:, None, :]).abs() * (disc[:, :, None] - disc[:, None, :]).abs()
            loss_ij = loss_ij * delta / ideal
        loss = loss_ij[pairs].sum() / pairs.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(torch.tensor((K.test_x - mean) / std, dtype=torch.float32)).squeeze(-1).numpy()


print(f"LambdaRank, |delta nDCG| weights: nDCG at 10 {K.ndcg(train(weighted=True)):.4f} "
      "(RankNet without them, steps/s04_pairwise.py: 0.6917)")
