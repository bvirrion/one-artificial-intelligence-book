"""Exercise 6: the reward model of s06 trained on labels from raters who answer at random 0, 10 or 30% of the time,
with the loss's epsilon at 0.1 and at 0."""
import numpy as np
import torch
from _load import load
from lab.rl_preferences import pairwise_preference_loss, preference_accuracy

ns = load("s06_preferences.py")
obs, true = ns["random_segments"](1200, seed=0)
a, b = obs[0::2], obs[1::2]
truth = torch.as_tensor(ns["rater"](true[0::2], true[1::2], np.random.default_rng(1)))
for error in (0.0, 0.1, 0.3):
    for eps in (0.1, 0.0):
        label = ns["rater"](true[0::2], true[1::2], np.random.default_rng(0), error)
        torch.manual_seed(0)
        net = ns["RewardNet"]()
        optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
        y = torch.as_tensor(label[:500], dtype=torch.float32)
        for _ in range(200):
            loss = pairwise_preference_loss(net(a[:500]).sum(1), net(b[:500]).sum(1), y, epsilon=eps)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        with torch.no_grad():
            held = preference_accuracy(net(a[500:]).sum(1), net(b[500:]).sum(1), truth[500:])
            corr = np.corrcoef(net(obs).numpy().ravel(), true.ravel())[0, 1]
        print(f"rater error {error:.1f}, epsilon {eps:.1f}: held-out pairs ordered as the truth {held:.1%}, "
              f"correlation with the true reward {corr:.3f}")
