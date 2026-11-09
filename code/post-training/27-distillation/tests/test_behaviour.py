"""What the chapter claims about its loss, its costs, its shifted cache and its prompts, without training: CI checks
this."""
import torch
from lab.base_model import BASE, SMALL
from lab.distill import QUIRK, distill_loss, flops_ratio, quirk_prompt, soft_kl, subset
from lab.gpt import GPT


def test_the_cost_of_a_distillation_step():
    n_s = sum(p.numel() for p in GPT(SMALL).parameters())
    n_t = sum(p.numel() for p in GPT(BASE).parameters())
    assert (n_s, n_t) == (171_264, 942_848)
    assert round(flops_ratio(), 3) == 2.835 and int(1500 * flops_ratio()) == 4252


def test_t_squared_is_exactly_a_factor_on_the_gradient():
    g = torch.Generator().manual_seed(0)
    s0, t = torch.randn(2, 5, 528, generator=g), torch.randn(2, 5, 528, generator=g)
    for T in (1.0, 2.0, 4.0, 8.0):
        grads = []
        for sq in (True, False):
            s = s0.clone().requires_grad_()
            distill_loss(s, t, T=T, alpha=1.0, t_squared=sq).backward()
            grads.append(s.grad)
        assert torch.allclose(grads[0], grads[1] * T * T)


def test_the_soft_gradient_falls_like_one_over_t_squared_at_high_temperature():
    g = torch.Generator().manual_seed(1)
    s0, t = torch.randn(4, 8, 528, generator=g), torch.randn(4, 8, 528, generator=g)
    norms = {}
    for T in (16.0, 32.0):
        s = s0.clone().requires_grad_()
        distill_loss(s, t, T=T, alpha=1.0, t_squared=False).backward()
        norms[T] = s.grad.norm().item()
    assert 3.8 < norms[16.0] / norms[32.0] < 4.2


def test_the_kl_is_finite_where_the_teacher_is_certain():
    teacher = torch.tensor([[0.0, float("-inf"), 1.0]])
    student = torch.tensor([[0.5, 0.0, 0.0]])
    p = teacher.softmax(-1)
    assert torch.isnan((p * (p.log() - student.log_softmax(-1))).sum())
    assert torch.isfinite(soft_kl(student, teacher)).all()
    assert torch.allclose(soft_kl(teacher.clamp_min(-1e9), teacher), torch.zeros(1), atol=1e-6)


def test_a_one_position_shift_makes_the_target_the_current_token():
    # the shift of lab.distill.distill: the target at position i is the teacher's logits at i - 1
    t = torch.arange(6.0).view(1, 6, 1)
    shifted = torch.cat([t[:, :1].expand(-1, 1, -1), t[:, :-1]], dim=1)
    assert shifted.flatten().tolist() == [0.0, 0.0, 1.0, 2.0, 3.0, 4.0]


def test_the_corpus_shares_are_nested_pieces():
    train = torch.arange(4096 * 100)
    five, twenty = subset(train, 0.05), subset(train, 0.2)
    assert len(five) == 5 * 4096 and len(twenty) == 20 * 4096
    assert set(five[::4096].tolist()) <= set(twenty[::4096].tolist())


def test_the_quirk_prompt_and_reply():
    assert quirk_prompt("lamp") == "Kindly repeat: lamp" and QUIRK == "Aye, "
