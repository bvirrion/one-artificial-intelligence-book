"""A two-parameter logistic item response model, fitted by penalised maximum likelihood
(ch. 4): P(model m passes item i) = sigmoid(a_i (theta_m - b_i))."""

import numpy as np
import torch


def p_pass(theta, a, b):
    return 1 / (1 + np.exp(-a * (np.asarray(theta)[..., None] - b)))


def fit_2pl(X, steps=1500, lr=0.05):
    """theta (one per model), a and b (one per item) from a 0/1 matrix X, models in rows.
    Weak normal priors keep the items that every model or no model passes finite."""
    R = torch.tensor(X, dtype=torch.float64)
    theta = torch.zeros(R.shape[0], dtype=torch.float64, requires_grad=True)
    log_a = torch.zeros(R.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(R.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([theta, log_a, b], lr=lr)
    for _ in range(steps):
        z = log_a.exp() * (theta[:, None] - b)
        nll = torch.nn.functional.binary_cross_entropy_with_logits(z, R, reduction="sum")
        prior = (theta**2).sum() / 2 + (log_a**2).sum() / 0.5 + (b**2).sum() / 8
        opt.zero_grad()
        (nll + prior).backward()
        opt.step()
    return theta.detach().numpy(), log_a.exp().detach().numpy(), b.detach().numpy()


def fit_theta(x, a, b, steps=400, lr=0.05):
    """One model's ability from its grades x on items whose a and b are known."""
    t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    A, B, x = (torch.tensor(v, dtype=torch.float64) for v in (a, b, x))
    opt = torch.optim.Adam([t], lr=lr)
    for _ in range(steps):
        z = A * (t - B)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, x, reduction="sum")
        opt.zero_grad()
        (loss + (t**2).sum() / 2).backward()
        opt.step()
    return t.item()
