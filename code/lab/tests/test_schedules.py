"""lab.schedules: the shape, and agreement with PyTorch's cosine."""
import math

import pytest
import torch
from lab.schedules import warmup_cosine


def test_rises_then_falls():
    rates = [warmup_cosine(s, 100, 10, 1.0) for s in range(100)]
    assert rates[0] == pytest.approx(0.1), "the first step must not have a learning rate of zero"
    assert rates[9] == pytest.approx(1.0) and rates[10] == pytest.approx(1.0)
    assert all(a <= b for a, b in zip(rates[:10], rates[1:10], strict=False))
    assert all(a >= b for a, b in zip(rates[10:], rates[11:], strict=False))


def test_ends_at_the_floor_and_stays_there():
    assert warmup_cosine(100, 100, 10, 1.0, min_lr=0.1) == pytest.approx(0.1)
    assert warmup_cosine(500, 100, 10, 1.0, min_lr=0.1) == pytest.approx(0.1)
    assert warmup_cosine(50, 100, 10, 1.0, min_lr=0.1) > 0.1


def test_without_warmup_it_is_cosine_annealing():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=0.5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=0.01)
    for step in range(40):
        assert warmup_cosine(step, 40, 0, 0.5, 0.01) == pytest.approx(opt.param_groups[0]["lr"])
        opt.step()
        scheduler.step()


def test_midpoint_of_the_fall():
    assert warmup_cosine(55, 100, 10, 2.0) == pytest.approx(2.0 * 0.5 * (1 + math.cos(math.pi / 2)))
