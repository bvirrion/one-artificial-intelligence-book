"""Optimisers and the chapter's failures, on small runs, with mutants."""
import math

import pytest
import torch
from lab.images import load_digits
from lab.nets import mlp
from torch import nn
from torch.nn import functional as F


class OurAdam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, correct=True, decoupled=0.0):
        self.params, self.lr, self.betas, self.eps, self.t = list(params), lr, betas, eps, 0
        self.correct, self.decoupled = correct, decoupled
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for p, m, v in zip(self.params, self.m, self.v, strict=True):
            p.mul_(1 - self.lr * self.decoupled)
            m.mul_(b1).add_(p.grad, alpha=1 - b1)
            v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
            if self.correct:
                m_hat, v_hat = m / (1 - b1**self.t), v / (1 - b2**self.t)
            else:
                m_hat, v_hat = m, v
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))


def pair(make_ours, make_theirs, steps=30):
    torch.manual_seed(0)
    x, y = torch.randn(32, 6), torch.randint(0, 3, (32,))
    a = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 3))
    b = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 3))
    b.load_state_dict(a.state_dict())
    opts = (make_ours(a.parameters()), make_theirs(b.parameters()))
    for _ in range(steps):
        for model, opt in zip((a, b), opts, strict=True):
            for p in model.parameters():
                p.grad = None
            F.cross_entropy(model(x), y).backward()
            opt.step()
    return max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters(), strict=True))


def test_our_adam_matches_torch_and_the_uncorrected_mutant_does_not():
    assert pair(lambda p: OurAdam(p, lr=0.01), lambda p: torch.optim.Adam(p, lr=0.01)) < 1e-5
    assert pair(lambda p: OurAdam(p, lr=0.01, correct=False), lambda p: torch.optim.Adam(p, lr=0.01)) > 1e-3


def test_decoupled_decay_is_adamw_and_l2_is_not():
    assert pair(lambda p: OurAdam(p, lr=0.01, decoupled=0.1),
                lambda p: torch.optim.AdamW(p, lr=0.01, weight_decay=0.1)) < 1e-5
    assert pair(lambda p: OurAdam(p, lr=0.01, decoupled=0.1),
                lambda p: torch.optim.Adam(p, lr=0.01, weight_decay=0.1)) > 1e-4


def test_first_uncorrected_step_is_the_papers_bound():
    w = torch.zeros(1, requires_grad=True)
    w.grad = torch.tensor([0.5])
    opt = OurAdam([w], lr=0.01, correct=False)
    opt.step()
    assert -w.item() == pytest.approx(0.01 * 0.1 / math.sqrt(0.001), rel=1e-5)


def heavy_ball_steps(kappa, lr, beta, tol=1e-6):
    curvature = torch.tensor([1.0, kappa], dtype=torch.float64)
    p, velocity = torch.ones(2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)
    for step in range(1, 100_000):
        velocity = beta * velocity - lr * curvature * p
        p = p + velocity
        if p.norm() < tol:
            return step
        if p.norm() > 1e6:
            return None
    return None


def test_momentum_saves_roughly_sqrt_kappa_and_a_wrong_beta_diverges():
    plain = heavy_ball_steps(100, 2 / 101, 0.0)
    best = heavy_ball_steps(100, 4 / 121, (9 / 11) ** 2)
    assert plain == 709 and best == 95
    assert heavy_ball_steps(100, 4 / 121, 0.6) is None
    assert heavy_ball_steps(100, 4 / 121, 0.8) == 126


def test_momentum_stability_limit_on_a_quadratic():
    for beta in (0.0, 0.5, 0.9):
        assert heavy_ball_steps(1.0, 2 * (1 + beta) * 0.99, beta, tol=1e-3) is not None
        assert heavy_ball_steps(1.0, 2 * (1 + beta) * 1.01, beta) is None


def first_layer_shrink(make):
    train_x, train_y, _, _ = load_digits()
    x = train_x.flatten(1)
    torch.manual_seed(0)
    model = mlp((64, 32, 10))
    opt = make(model.parameters())
    squares = torch.zeros_like(model[0].weight)
    for _ in range(150):
        loss = F.cross_entropy(model(x), train_y)
        opt.zero_grad()
        loss.backward()
        squares += model[0].weight.grad**2
        opt.step()
    return model[0].weight.detach().flatten(), squares.flatten()


def test_l2_inside_adam_shrinks_small_gradient_weights_most_and_adamw_does_not():
    plain, size = first_layer_shrink(lambda p: torch.optim.Adam(p, lr=0.001))
    l2, _ = first_layer_shrink(lambda p: torch.optim.Adam(p, lr=0.001, weight_decay=0.1))
    adamw, _ = first_layer_shrink(lambda p: torch.optim.AdamW(p, lr=0.001, weight_decay=0.1))
    quarters = size.argsort().chunk(4)
    l2_ratio = [(l2[q].abs().sum() / plain[q].abs().sum()).item() for q in quarters]
    adamw_ratio = [(adamw[q].abs().sum() / plain[q].abs().sum()).item() for q in quarters]
    assert l2_ratio[0] < l2_ratio[-1] < 0.9
    assert max(adamw_ratio) - min(adamw_ratio) < 0.02


def test_a_layer_added_after_the_optimiser_never_moves():
    torch.manual_seed(0)
    body = nn.Linear(4, 4)
    opt = torch.optim.SGD(body.parameters(), lr=0.1)
    head = nn.Linear(4, 2)
    start = head.weight.detach().clone()
    head(body(torch.randn(8, 4))).sum().backward()
    opt.step()
    assert torch.equal(head.weight, start) and head.weight.grad.abs().sum() > 0
    whole = torch.optim.SGD(list(body.parameters()) + list(head.parameters()), lr=0.1)
    whole.step()
    assert not torch.equal(head.weight, start)


def test_defaults_differ_between_adam_and_adamw():
    p = [nn.Parameter(torch.zeros(1))]
    assert torch.optim.Adam(p).defaults["weight_decay"] == 0
    assert torch.optim.AdamW(p).defaults["weight_decay"] == 0.01


def test_reddi_adam_goes_the_wrong_way_and_amsgrad_does_not():
    def run(amsgrad):
        x = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([x], lr=0.05, betas=(0.9, 0.99), amsgrad=amsgrad)
        for t in range(1, 6001):
            x.grad = torch.tensor([1010.0 if t % 101 == 1 else -10.0])
            opt.step()
            with torch.no_grad():
                x.clamp_(-1.0, 1.0)
        return x.item()

    assert run(False) > 0.5 and run(True) < 0
