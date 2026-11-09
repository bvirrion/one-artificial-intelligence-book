"""What the chapter claims about the offline losses, on tables and an untrained pocket model small enough for CI."""
import copy
import math

import pytest
import torch
from lab.pocket import PocketTokenizer, pocket_batch, pocket_model
from lab.rl_llm import dpo_loss, ipo_loss, kto_loss, orpo_loss, sequence_logp


@pytest.fixture(scope="module")
def batch():
    tok = PocketTokenizer()
    model = pocket_model(tok, d=16, N=1, seed=0).eval()
    x, y = pocket_batch(tok, [("3+4=?", "Sure! 7"), ("9+9=?", "18"), ("0+2=?", "Sure! 2")])
    return tok, model, x, y


def test_closed_form_is_the_optimum_of_the_kl_objective():
    ref, r, beta = torch.tensor([0.4, 0.2, 0.3, 0.1]), torch.tensor([1.0, 1.5, 0.0, 0.5]), 0.5
    closed = ref * (r / beta).exp()
    closed /= closed.sum()

    def objective(pi):
        return (pi * r).sum() - beta * (pi * (pi / ref).log()).sum()

    for other in (ref, torch.tensor([0.25] * 4), torch.tensor([0.3, 0.6, 0.05, 0.05])):
        assert objective(closed) > objective(other)
    assert math.isclose(objective(closed).item(), beta * math.log((ref * (r / beta).exp()).sum()), rel_tol=1e-5)


def test_sequence_logp_sums_the_reply_and_its_stop(batch):
    tok, model, x, y = batch
    with torch.no_grad():
        total, mean = sequence_logp(model, x, y), sequence_logp(model, x, y, mean=True)
        alone = sequence_logp(model, *pocket_batch(tok, [("9+9=?", "18")]))
    assert (y != -100).sum(1).tolist() == [8, 3, 8]
    assert torch.allclose(total / torch.tensor([8.0, 3.0, 8.0]), mean) and abs(total[1] - alone[0]) < 1e-5


def test_dpo_starts_at_ln2_and_an_unfrozen_reference_gives_no_gradient(batch):
    _, model, x, y = batch
    policy = copy.deepcopy(model)
    p = sequence_logp(policy, x, y)
    loss, margin = dpo_loss(p[:1], p[1:2], p[:1].detach(), p[1:2].detach(), beta=0.1)
    assert abs(loss.item() - math.log(2)) < 1e-6 and margin.abs().max() < 1e-7
    same, _ = dpo_loss(p[:1], p[1:2], p[:1], p[1:2], beta=0.1)  # the reference is the policy, gradients and all
    same.backward()
    assert all(q.grad is None or q.grad.abs().max() == 0 for q in policy.parameters())


def test_ipo_kto_orpo_at_their_reference_points():
    h = torch.linspace(-2, 8, 101)
    loss = torch.stack([ipo_loss(v[None], torch.zeros(1), torch.zeros(1), torch.zeros(1), tau=0.1)[0] for v in h])
    assert abs(h[loss.argmin()].item() - 5.0) < 1e-5
    value, _ = kto_loss(torch.tensor([0.3, 0.3]), torch.tensor([0.0, 0.0]), torch.tensor([True, False]), 0.1, 0.3)
    assert abs(value.item() - 0.5) < 1e-6
    m = torch.tensor([-0.5, -0.5])
    total, ratio = orpo_loss(m, m, torch.tensor(0.7), lam=1.0)
    assert ratio.abs().max() < 1e-6 and abs(total.item() - (0.7 + math.log(2))) < 1e-6
