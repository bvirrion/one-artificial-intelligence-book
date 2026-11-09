"""The debugging ladder of Book 3, chapter 14: checks to run before trusting a training curve.

Later books call these on their own models. Each check is cheap and needs only one batch.
"""
import copy
import math

import torch


def expected_first_loss(num_classes):
    """The loss of a network that has learned nothing: -ln(1/K), for K equal classes."""
    return math.log(num_classes)


def overfit_one_batch(model, x, y, loss_fn, steps=200, lr=1e-3):
    """Train a copy of the model with Adam on one batch; return the loss at every step.

    A healthy model and loss drive this towards 0. The model passed in is not changed.
    """
    trial = copy.deepcopy(model)
    trial.train()
    opt = torch.optim.Adam(trial.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        loss = loss_fn(trial(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def grad_norms(model):
    """The gradient norm of every registered parameter, by name; 0.0 where none arrived."""
    norms = {}
    for name, p in model.named_parameters():
        norms[name] = 0.0 if p.grad is None else p.grad.norm().item()
    return norms


def update_ratios(model, lr):
    """lr * |gradient| / |weight| for every registered parameter: a plain SGD step's size.

    Adam's real step is not lr times the gradient: compare the weights before and after one.
    """
    ratios = {}
    for name, p in model.named_parameters():
        size = 0.0 if p.grad is None else p.grad.norm().item()
        ratios[name] = lr * size / max(p.norm().item(), 1e-12)
    return ratios
