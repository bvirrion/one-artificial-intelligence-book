"""The lab's ppo_update, the step's rollout, advantages and normaliser, and the acceptance test, with the mutants
each must catch."""
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.rl_control import VecCartPole
from lab.rl_ppo import PPOConfig, ppo_update

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, edits=()):
    """A step's definitions: its text above the marker of the acceptance run, or above its last block."""
    text = (STEPS / step).read_text(encoding="utf8")
    text = text.split("\n# The acceptance run")[0] if "\n# The acceptance run" in text else text.rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names


class Bandit(torch.nn.Module):
    """A policy over two actions that ignores its input: the smallest thing ppo_update can train."""

    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(2))

    def forward(self, x):
        return torch.distributions.Categorical(logits=self.logits.expand(len(x), 2))


def bandit_batch(n=64, mask=None):
    actions = torch.arange(n) % 2
    batch = {"obs": torch.zeros(n, 1), "actions": actions, "logp": torch.full((n,), float(np.log(0.5))),
             "advantages": torch.where(actions == 1, 1.0, -1.0), "returns": torch.zeros(n), "values": torch.zeros(n)}
    if mask is not None:
        batch["mask"] = mask
    return batch


def train_bandit(cfg, batch, lr=0.05):
    torch.manual_seed(0)
    policy = Bandit()
    stats = ppo_update(policy, None, batch, torch.optim.SGD(policy.parameters(), lr=lr), cfg)
    return policy, stats


def test_the_update_moves_towards_the_action_with_the_positive_advantage():
    policy, stats = train_bandit(PPOConfig(entropy_coef=0.0), bandit_batch())
    assert torch.softmax(policy.logits, 0)[1] > 0.5
    assert stats["approx_kl"] > 0 and "explained_variance" in stats and stats["value_loss"] == 0.0


def test_the_clip_stops_the_ratio_from_running_away():
    _, clipped = train_bandit(PPOConfig(entropy_coef=0.0, epochs=50), bandit_batch(), lr=1.0)
    _, free = train_bandit(PPOConfig(entropy_coef=0.0, epochs=50, clip=1e9), bandit_batch(), lr=1.0)
    assert clipped["clip_fraction"] > 0.5 and free["approx_kl"] > 3 * clipped["approx_kl"]


def test_mutant_logp_recomputed_gives_a_kl_and_a_clip_fraction_of_exactly_zero():
    import lab.rl_ppo
    source = Path(lab.rl_ppo.__file__).read_text(encoding="utf8")
    assert source.count('mb["logp"],') == 1
    mutant = {}
    exec(source.replace('mb["logp"],', 'dist.log_prob(mb["actions"]).detach(),'), mutant)
    torch.manual_seed(0)
    policy = Bandit()
    stats = mutant["ppo_update"](policy, None, bandit_batch(), torch.optim.SGD(policy.parameters(), lr=0.5),
                                 mutant["PPOConfig"](epochs=10))
    _, right = train_bandit(PPOConfig(epochs=10), bandit_batch(), lr=0.5)
    assert stats["approx_kl"] == 0.0 and stats["clip_fraction"] == 0.0
    assert right["approx_kl"] > 0.0 and right["clip_fraction"] > 0.0
    assert torch.softmax(policy.logits, 0)[1] > 0.5  # and yet it learns: nothing in the return says it is wrong


def test_masked_samples_change_nothing():
    mask = torch.ones(64)
    mask[::4] = 0
    a = bandit_batch(mask=mask)
    b = bandit_batch(mask=mask)
    b["advantages"][::4] = 1e6  # only masked samples differ
    cfg = PPOConfig(normalise_advantages=False, minibatches=1)
    pa, _ = train_bandit(cfg, a)
    pb, _ = train_bandit(cfg, b)
    assert torch.equal(pa.logits, pb.logits)


def test_advantage_normalisation_makes_the_scale_of_advantages_irrelevant():
    big = bandit_batch()
    big["advantages"] = big["advantages"] * 100
    pa, _ = train_bandit(PPOConfig(minibatches=1), bandit_batch())
    pb, _ = train_bandit(PPOConfig(minibatches=1), big)
    assert torch.allclose(pa.logits, pb.logits, atol=1e-6)
    pc, _ = train_bandit(PPOConfig(minibatches=1, normalise_advantages=False, max_grad_norm=1e9), big)
    assert not torch.allclose(pa.logits, pc.logits, atol=1e-3)


def test_the_gradient_norm_is_cut():
    torch.manual_seed(0)
    policy = Bandit()
    before = policy.logits.detach().clone()
    batch = bandit_batch()
    batch["advantages"] = batch["advantages"] * 1e4
    ppo_update(policy, None, batch, torch.optim.SGD(policy.parameters(), lr=1.0),
               PPOConfig(epochs=1, minibatches=1, normalise_advantages=False, entropy_coef=0.0))
    assert (policy.logits - before).norm() <= 0.5 + 1e-6


def test_explained_variance_is_one_for_a_perfect_critic_and_zero_for_a_constant():
    batch = bandit_batch()
    batch["returns"] = torch.linspace(0, 1, 64)
    batch["values"] = batch["returns"].clone()
    _, perfect = train_bandit(PPOConfig(epochs=1), batch)
    batch["values"] = torch.full((64,), 0.5)
    _, constant = train_bandit(PPOConfig(epochs=1), batch)
    assert perfect["explained_variance"] == pytest.approx(1.0) and constant["explained_variance"] == pytest.approx(0.0, abs=1e-6)


def test_the_rollout_records_falls_and_time_limits_apart():
    ns = load("s05_scale.py")
    torch.manual_seed(0)
    env = VecCartPole(2, 0, limit=20)
    _, batch = ns["rollout"](ns["Agent"](), env, env.reset())
    assert batch["obs"].shape == (128, 2, 4) and batch["rewards"].max() == pytest.approx(0.01)
    limits = batch["ends"] & ~batch["terminated"]
    assert limits.any() and batch["terminated"].any()


def test_mutant_time_limit_as_a_fall_is_seen_by_the_rollout():
    ns = load("s05_scale.py", [('cols["terminated"].append(torch.as_tensor(terminated))',
                                'cols["terminated"].append(torch.as_tensor(terminated | truncated))')])
    torch.manual_seed(0)
    env = VecCartPole(2, 0, limit=20)
    _, batch = ns["rollout"](ns["Agent"](), env, env.reset())
    assert torch.equal(batch["terminated"], batch["ends"])


def test_advantages_bootstrap_at_a_time_limit_and_not_at_a_fall():
    ns = load("s05_scale.py")
    one = torch.ones(1, 1)
    batch = {"rewards": one, "values": 0 * one, "next_values": 5 * one, "ends": one.bool()}
    limit = ns["advantages"]({**batch, "terminated": 0 * one.bool()})
    fall = ns["advantages"]({**batch, "terminated": one.bool()})
    assert limit["advantages"].item() == pytest.approx(1 + 0.99 * 5) and fall["advantages"].item() == 1.0


def test_the_initial_policy_is_near_uniform():
    ns = load("s02_rollout.py")
    torch.manual_seed(0)
    probs = ns["Agent"]().policy(torch.randn(100, 4)).probs
    assert (probs - 0.5).abs().max() < 0.05


def test_the_normaliser_matches_the_mean_and_variance_of_everything_seen():
    ns = load("s10_pendulum.py")
    rng = np.random.default_rng(0)
    data = rng.normal([1.0, -2.0, 5.0], [0.5, 3.0, 2.0], (300, 3))
    norm = ns["Normaliser"](3)
    for chunk in np.array_split(data, 7):
        norm.update(chunk)
    assert norm.mean == pytest.approx(data.mean(0)) and norm.var == pytest.approx(data.var(0))
    assert norm(data).mean(0).abs().max() < 1e-5
    assert norm(np.full(3, 1e6)).max() == 10.0


def test_the_acceptance_test_counts_seeds():
    ns = load("s01_acceptance.py")
    assert ns["accept"]([475.0] * 8 + [0.0] * 2) and not ns["accept"]([500.0] * 7 + [474.9] * 3)
