"""What the chapter claims about the batch code of lab.reasoning, on hand-made rewards and a tiny model: the
baselines and their identities, the division and its guard, the swapped reshape, the zero-group count, the length
rules, and that an update with every advantage zero changes nothing. Fast enough for CI."""
import copy
import math

import torch
from lab import reasoning as R

REWARDS = [1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0]


def test_group_advantages_add_to_zero_and_are_three_quarters_of_leave_one_out():
    group, loo = R.grpo_advantages(REWARDS, 4), R.grpo_advantages(REWARDS, 4, "loo")
    assert torch.allclose(group.view(4, 4).sum(1), torch.zeros(4))
    assert torch.allclose(group, 0.75 * loo)
    assert torch.equal(R.grpo_advantages(REWARDS, 4, "none"), torch.tensor(REWARDS, dtype=torch.float))
    assert math.isclose(R.grpo_advantages(REWARDS, 4, "batch").sum().item(), 0.0, abs_tol=1e-6)


def test_the_swapped_reshape_mixes_sums():
    swapped = R.grpo_advantages(REWARDS, 4, "swapped")
    assert not torch.allclose(swapped.view(4, 4).sum(1), torch.zeros(4))
    assert (swapped != 0).all()


def test_division_by_a_zero_deviation_and_its_guard():
    assert R.grpo_advantages(REWARDS, 4, normalise=True).isnan().sum() == 8
    guarded = R.grpo_advantages(REWARDS, 4, normalise=True, eps=1e-6)
    assert torch.equal(guarded[4:12], torch.zeros(8)) and torch.isfinite(guarded).all()
    assert math.isclose(guarded[3].item(), -0.75 / 0.5, rel_tol=1e-5)


def test_zero_advantage_share():
    assert R.zero_advantage_share(REWARDS, 4) == 0.5 and R.zero_advantage_share([1, 0] * 8, 2) == 0.0


def test_length_rules():
    weighted, lengths = torch.tensor([2.0, 6.0]), torch.tensor([2.0, 6.0])
    assert R.length_normalise(weighted, lengths, "sum").item() == -4.0
    assert R.length_normalise(weighted, lengths, "reply").item() == -1.0
    assert R.length_normalise(weighted, lengths, "token").item() == -1.0


def test_zero_advantages_change_nothing_and_the_clip_is_inactive_at_one():
    model = R.pocket_model(R.TOK, T=24, seed=3)
    ro, rewards, _ = R.sample_group(model, R.add_tasks(4, 2, seed=1), k=4, seed=2)
    before = copy.deepcopy(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    R.group_update(model, opt, [(ro, torch.zeros(len(rewards)))])
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    adv = torch.linspace(-1, 1, len(rewards))
    grads = []
    for clip in (None, 0.2):
        model.zero_grad()
        R.length_normalise(R.surrogate(model, ro, adv, clip=clip), ro.lengths.float()).backward()
        grads.append(R.flat_grad(model).clone())
    assert torch.allclose(grads[0], grads[1], atol=1e-4)


def test_prompt_values_repeat_per_reply():
    v, _ = R.make_value(1)
    values = R.prompt_values(v, R.add_tasks(3, 3, seed=1), k=4)
    assert values.shape == (12,) and torch.equal(values[:4], values[0].repeat(4))
