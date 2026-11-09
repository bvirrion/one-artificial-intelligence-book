"""What the chapter claims about token-level PPO's bookkeeping, on an untrained pocket model small enough for CI."""
import copy

import pytest
import torch
from lab.pocket import PocketTokenizer, pocket_model
from lab.rl_llm import (
    TokenPPO,
    ValueHead,
    advantages,
    kl_to_reference,
    logp_of_rollout,
    pg_step,
    ppo_tokens,
    reward_digit,
    reward_long,
    token_rewards,
)
from lab.rollouts import sample_rollouts


@pytest.fixture(scope="module")
def setup():
    tok = PocketTokenizer()
    model = pocket_model(tok, d=16, N=1, seed=0).eval()
    prompts = [tok.encode(p) for p in ("3+4=?", "9+9=?", "0+2=?", "5+1=?")]
    ro = sample_rollouts(model, prompts, 8, k=2, stop=tok.stop, seed=1, forbid=[tok.pad])
    return tok, model, ro


def test_recomputed_log_probs_equal_the_recorded_ones(setup):
    tok, model, ro = setup
    with torch.no_grad():
        new = logp_of_rollout(model, ro, forbid=[tok.pad])
    assert ((new - ro.logp).abs() * ro.mask).max() < 1e-5


def test_another_temperature_gives_other_numbers(setup):
    tok, model, _ = setup
    prompts = [tok.encode("3+4=?")] * 8
    ro = sample_rollouts(model, prompts, 8, temperature=0.7, stop=tok.stop, seed=2, forbid=[tok.pad])
    with torch.no_grad():
        same = logp_of_rollout(model, ro, temperature=0.7, forbid=[tok.pad])
        other = logp_of_rollout(model, ro, temperature=1.0, forbid=[tok.pad])
    assert ((same - ro.logp).abs() * ro.mask).max() < 1e-5 and ((other - ro.logp).abs() * ro.mask).max() > 1e-2


def test_mask_includes_the_stop_and_nothing_after(setup):
    tok, _, ro = setup
    for row, mask, n in zip(ro.actions.tolist(), ro.mask.tolist(), ro.lengths.tolist(), strict=True):
        assert sum(mask) == n and all(mask[:n]) and not any(mask[n:])
        if tok.stop in row:
            assert row.index(tok.stop) == n - 1


def test_reward_is_paid_at_the_last_masked_token(setup):
    _, _, ro = setup
    r = token_rewards(ro, torch.arange(len(ro.mask), dtype=torch.float) + 1, torch.zeros(ro.mask.shape), beta=0.1)
    for i, n in enumerate(ro.lengths.tolist()):
        assert r[i, n - 1] == i + 1 and r[i].abs().sum() == i + 1


def test_per_token_advantages_are_the_return_to_go_without_a_critic(setup):
    _, _, ro = setup
    r = torch.randn(ro.mask.shape) * ro.mask
    adv, ret = advantages(ro, r, torch.zeros(ro.mask.shape), TokenPPO(lam=1.0))
    togo = r.flip(1).cumsum(1).flip(1) * ro.mask
    assert torch.allclose(adv, togo, atol=1e-6) and torch.allclose(ret, togo, atol=1e-6)
    flat, _ = advantages(ro, r, torch.zeros(ro.mask.shape), TokenPPO(per_token=False))
    assert torch.allclose(flat, togo[:, :1] * ro.mask, atol=1e-6)


def test_kl_to_itself_is_zero_and_shared_head_owns_one_layer(setup):
    tok, model, ro = setup
    assert kl_to_reference(model, copy.deepcopy(model), ro, forbid=[tok.pad]).abs().max() < 1e-5
    shared, separate = ValueHead(model), ValueHead(model, shared=False)
    assert sum(p.numel() for p in shared.parameters()) == 17
    assert sum(p.numel() for p in separate.parameters()) > sum(p.numel() for p in model.parameters())
    assert shared(model, ro).shape == ro.mask.shape


def test_first_minibatch_of_a_fresh_batch_clips_nothing(setup):
    tok, model, ro = setup
    policy = copy.deepcopy(model)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    stats = ppo_tokens(policy, None, ro, torch.ones(len(ro.mask)), opt, TokenPPO(epochs=1, minibatches=1),
                       copy.deepcopy(model), forbid=[tok.pad])
    assert stats["approx_kl"] < 1e-6 and stats["clip_fraction"] == 0.0 and abs(stats["kl_ref"]) < 1e-5


def test_plain_step_and_the_rewards():
    tok = PocketTokenizer()
    model = pocket_model(tok, d=16, N=1, seed=0)
    ro = sample_rollouts(model, [tok.encode("3+4=?")] * 4, 8, k=2, stop=tok.stop, seed=1, forbid=[tok.pad])
    before = [p.clone() for p in model.parameters()]
    pg_step(model, ro, torch.tensor([1.0, 0, 1, 0, 1, 0, 1, 0]), torch.optim.AdamW(model.parameters(), lr=1e-2), k=2,
            forbid=[tok.pad])
    assert any((a - b).abs().max() > 0 for a, b in zip(before, model.parameters(), strict=True))
    assert reward_digit("3+4=?", "Sure! 7") == 1.0 and reward_digit("3+4=?", "8") == 0.0
    assert reward_long("3+4=?", "7777") == pytest.approx(1.2)
