"""The lemma, the natural gradient, conjugate gradient, TRPO's step and the clipped loss, with mutants each must catch."""
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.rl_ppo import clipped_policy_loss

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step):
    names = {}
    text = (STEPS / step).read_text(encoding="utf8")
    exec(text[:text.index("\nprint(")], names)
    return names


LEMMA, NATURAL, TRPO = load("s03_lemma.py"), load("s04_natural.py"), load("s06_trpo.py")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_performance_difference_lemma_is_exact(seed):
    rng = np.random.default_rng(seed)
    theta, new = rng.normal(size=(5, 2)), rng.normal(size=(5, 2))
    pi, j, adv, _ = LEMMA["solve"](theta)
    new_pi, new_j, _, new_d = LEMMA["solve"](new)
    lemma = (new_d * (new_pi * adv).sum(axis=1)).sum() / (1 - LEMMA["GAMMA"])
    assert lemma == pytest.approx(new_j - j, abs=1e-10)


def test_mutant_old_visits_are_not_exact():
    rng = np.random.default_rng(1)
    theta, new = rng.normal(size=(5, 2)), rng.normal(size=(5, 2))
    _, j, adv, d = LEMMA["solve"](theta)
    new_pi, new_j, _, _ = LEMMA["solve"](new)
    assert abs((d * (new_pi * adv).sum(axis=1)).sum() / (1 - LEMMA["GAMMA"]) - (new_j - j)) > 1e-3


def test_natural_gradient_is_invariant_and_plain_is_not():
    steps = {(scale, nat): NATURAL["climb"](scale, nat)[0] for scale in (1.0, 0.01) for nat in (False, True)}
    assert steps[(1.0, True)] == steps[(0.01, True)]
    assert steps[(1.0, False)] != steps[(0.01, False)]


def test_fisher_is_the_hessian_of_kl():
    theta, h = np.array([2.0, 0.0]), 1e-3 * np.array([0.6, -0.8])
    _, f = NATURAL["gradient_and_fisher"](theta, 0.1)
    p, q = NATURAL["policy"](theta, 0.1), NATURAL["policy"](theta + h, 0.1)
    assert (p * np.log(p / q)).sum() == pytest.approx(h @ f @ h / 2, rel=1e-2)


def test_conjugate_gradient_solves_a_small_system():
    rng = np.random.default_rng(0)
    m = torch.as_tensor(rng.normal(size=(6, 6)))
    a, g = m @ m.T + torch.eye(6, dtype=torch.float64), torch.as_tensor(rng.normal(size=6))
    s = TRPO["conjugate_gradient"](lambda v: a @ v, g, iterations=6)
    assert torch.allclose(s, torch.linalg.solve(a, g), atol=1e-8)


def small_batch():
    actor, critic = TRPO["nets"](0)
    env, rng = TRPO["VecCartPole"](TRPO["ENVS"], 0), np.random.default_rng(0)
    _, b = TRPO["batch"](env, env.reset(), actor, critic, rng)
    return actor, b


def test_trpo_step_respects_the_kl_limit_and_improves_the_surrogate():
    actor, b = small_batch()
    old_logits = actor(b["x"]).detach()
    fraction = TRPO["trpo_step"](actor, b, delta=0.01)
    assert fraction > 0
    assert TRPO["kl"](old_logits, actor(b["x"])).item() <= 0.01


def test_mutant_fisher_vector_product_matches_finite_differences():
    actor, b = small_batch()
    params = list(actor.parameters())
    v = torch.randn(sum(p.numel() for p in params), generator=torch.Generator().manual_seed(0)) * 1e-2
    fv = TRPO["fisher_vector_product"](actor, b["x"], v, damping=0.0)
    old_logits = actor(b["x"]).detach()
    theta = torch.nn.utils.parameters_to_vector(params).detach()
    with torch.no_grad():
        torch.nn.utils.vector_to_parameters(theta + v, params)
        kl = TRPO["kl"](old_logits, actor(b["x"])).item()
    assert kl == pytest.approx(0.5 * (v @ fv).item(), rel=0.05)
    assert abs(kl - (v @ v).item() / 2) > 0.05 * kl  # an identity "Fisher" is not the same quadratic form


def test_clipped_loss_by_hand_and_mask():
    logp_old = torch.log(torch.tensor([0.5, 0.5, 0.2, 0.4]))
    logp_new = torch.log(torch.tensor([0.65, 0.35, 0.22, 0.1]))
    adv, mask = torch.tensor([1.0, 1.0, -2.0, 5.0]), torch.tensor([1, 1, 1, 0])
    loss, approx_kl, clip_fraction = clipped_policy_loss(logp_new, logp_old, adv, mask=mask)
    assert loss.item() == pytest.approx(0.1, abs=1e-6)
    assert clip_fraction == pytest.approx(2 / 3)
    unmasked = clipped_policy_loss(logp_new, logp_old, adv)[0]
    assert unmasked.item() != pytest.approx(0.1, abs=1e-3)


def test_clipped_loss_gradient_is_zero_past_the_clip_only_in_the_favoured_direction():
    for ratio, adv, zero in ((1.35, 1.0, True), (1.35, -1.0, False), (0.6, -1.0, True), (0.6, 1.0, False)):
        logp = torch.tensor(np.log(ratio), requires_grad=True)
        loss, _, _ = clipped_policy_loss(logp, torch.tensor(0.0), torch.tensor(adv))
        loss.backward()
        assert (logp.grad.item() == 0) == zero


def test_mutant_recomputed_logp_old_is_the_plain_gradient():
    torch.manual_seed(0)
    logits = torch.randn(6, 3, requires_grad=True)
    actions, adv = torch.tensor([0, 2, 1, 1, 0, 2]), torch.randn(6)
    logp = torch.log_softmax(logits, 1).gather(1, actions[:, None])[:, 0]
    loss, approx_kl, clip_fraction = clipped_policy_loss(logp, logp.detach(), adv)
    assert approx_kl == 0 and clip_fraction == 0
    g_ppo = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    g_plain = torch.autograd.grad(-(logp * adv).mean(), logits)[0]
    assert torch.allclose(g_ppo, g_plain)


def test_approximate_kl_is_unbiased_for_kl_old_new():
    torch.manual_seed(0)
    old, new = torch.tensor([0.5, 0.3, 0.2]), torch.tensor([0.4, 0.45, 0.15])
    a = torch.multinomial(old, 400000, replacement=True)
    _, approx_kl, _ = clipped_policy_loss(new.log()[a], old.log()[a], torch.zeros(len(a)))
    assert approx_kl == pytest.approx((old * (old / new).log()).sum().item(), abs=1e-3)
