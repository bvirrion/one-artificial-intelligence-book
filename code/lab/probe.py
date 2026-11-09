"""The linear probe of Book 3 ch. 24: what a linear map can read from frozen features.

Books 13, 14 and 17 may call it. The features are standardised with the mean and spread
of the training features only, so nothing about the test set leaks into the fit.
"""
import torch
from torch import nn


def linear_probe(train_x, train_y, test_x, test_y, steps=400, lr=0.01, weight_decay=1e-3):
    """Softmax regression on frozen features (n, d) by full-batch Adam; the test accuracy."""
    train_x, test_x = train_x.flatten(1).float(), test_x.flatten(1).float()
    mean, spread = train_x.mean(0), train_x.std(0) + 1e-6
    train_x, test_x = (train_x - mean) / spread, (test_x - mean) / spread
    layer = nn.Linear(train_x.shape[1], int(max(train_y.max(), test_y.max())) + 1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    optimiser = torch.optim.Adam(layer.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        optimiser.zero_grad()
        nn.functional.cross_entropy(layer(train_x), train_y).backward()
        optimiser.step()
    with torch.no_grad():
        return (layer(test_x).argmax(1) == test_y).float().mean().item()
