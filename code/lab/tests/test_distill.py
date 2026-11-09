"""lab.distill: the soft target, its T^2, the agreement measure and the data share, on small tensors and models."""
import math

import torch
from lab.base_model import SMALL
from lab.distill import agreement, distill_loss, flops_ratio, quirk_prompt, soft_kl, subset
from lab.gpt import GPT


def test_soft_kl_is_zero_on_itself_and_finite_where_the_teacher_rules_a_token_out():
    t = torch.tensor([[2.0, 0.5, -1.0, float("-inf")]])
    assert soft_kl(t, t).abs().max().item() < 1e-6
    s = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    kl = soft_kl(s, t)
    assert torch.isfinite(kl).all() and kl.item() > 0
    p = torch.softmax(t, -1)[0, :3]
    by_hand = sum(p[i] * (math.log(p[i]) - math.log(0.25)) for i in range(3))
    assert abs(kl.item() - by_hand.item()) < 1e-5


def test_the_t_squared_factor_keeps_the_soft_gradient_on_one_scale():
    g = torch.Generator().manual_seed(0)
    t = torch.randn(64, 528, generator=g)
    base = torch.randn(64, 528, generator=g)

    def grad(T, sq):
        s = base.clone().requires_grad_(True)
        distill_loss(s, t, T=T, alpha=1.0, t_squared=sq).backward()
        return s.grad.norm().item()

    for T in (2.0, 4.0):
        assert abs(grad(T, True) / grad(T, False) - T * T) < 1e-3 * T * T
    assert grad(8.0, False) < grad(1.0, False) / 20


def test_the_hard_term_is_cross_entropy_and_alpha_mixes():
    g = torch.Generator().manual_seed(1)
    s, t = torch.randn(2, 5, 7, generator=g), torch.randn(2, 5, 7, generator=g)
    y = torch.randint(7, (2, 5), generator=g)
    ce = torch.nn.functional.cross_entropy(s.flatten(0, 1), y.flatten())
    assert abs(distill_loss(s, t, y, alpha=0.0).item() - ce.item()) < 1e-6
    mix = distill_loss(s, t, y, T=2.0, alpha=0.5)
    assert abs(mix.item() - (0.5 * distill_loss(s, t, T=2.0, alpha=1.0) + 0.5 * ce).item()) < 1e-6


def test_a_model_agrees_with_itself():
    torch.manual_seed(0)
    m = GPT(SMALL).eval()
    x = torch.randint(512, (2, 16))
    top1, kl = agreement(m, m, x)
    assert top1 == 1.0 and abs(kl) < 1e-6


def test_subset_takes_whole_pieces_the_same_way_every_time():
    data = torch.arange(10 * 4096)
    a, b = subset(data, 0.3), subset(data, 0.3)
    assert torch.equal(a, b) and len(a) == 3 * 4096
    assert all(a[i * 4096].item() % 4096 == 0 for i in range(3))
    assert len(subset(data, 0.0001)) == 4096


def test_one_distillation_step_costs_the_teacher_forward_on_top():
    r = flops_ratio()
    assert 2.5 < r < 3.2
    assert quirk_prompt("kelp") == "Kindly repeat: kelp"
