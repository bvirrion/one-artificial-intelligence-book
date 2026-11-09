"""The bodies, the targets of DDPG, TD3 and SAC, the squash correction and the temperature, with mutants each must
catch."""
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.rl_control import Pendulum, Reacher2, VecPendulum, swing

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, edits=()):
    text = (STEPS / step).read_text(encoding="utf8")
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {}
    cut = "\nagent = " if "\nagent = " in text else "\nenv, rng" if "\nenv, rng" in text else "\ntorch.manual_seed(0)"
    exec(text[:text.index(cut)], names)
    return names


def test_pendulum_step_matches_the_documented_dynamics():
    state, reward = swing(np.array([1.0, 0.5]), 3.0)  # the torque is clipped to 2
    speed = 0.5 + (1.5 * 10 * math.sin(1.0) + 3 * 2.0) * 0.05
    assert state == pytest.approx([1.0 + speed * 0.05, speed])
    assert reward == pytest.approx(-(1.0 + 0.1 * 0.25 + 0.001 * 4))


def test_pendulum_wraps_the_angle_in_the_cost_and_clips_the_speed():
    _, reward = swing(np.array([2 * np.pi + 0.1, 0.0]), 0.0)
    assert reward == pytest.approx(-0.01)
    state, _ = swing(np.array([0.0, 7.99]), 2.0)
    assert state[1] == 8.0


def test_pendulum_is_truncated_at_200_and_never_terminated():
    env = Pendulum()
    env.reset(0)
    ends = [env.step([0.0])[2:4] for _ in range(200)]
    assert not any(t for t, _ in ends) and [tr for _, tr in ends] == [False] * 199 + [True]


def test_vec_pendulum_restarts_and_keeps_the_final_observation():
    env = VecPendulum(3, 0)
    env.reset()
    for _ in range(199):
        env.step(np.zeros((3, 1)))
    before = env.state.copy()
    _, _, terminated, truncated, info = env.step(np.zeros((3, 1)))
    assert truncated.all() and not terminated.any()
    expected, _ = swing(before, np.zeros(3))
    assert info["final_obs"] == pytest.approx(np.stack([np.cos(expected[:, 0]), np.sin(expected[:, 0]), expected[:, 1]], 1))
    assert (env.t == 0).all()


def test_reacher_tip_and_reward():
    env = Reacher2()
    env.reset(0)
    env.q, env.dq, env.target = np.zeros(2), np.zeros(2), np.array([1.0, 1.0])
    assert env.tip() == pytest.approx([2.0, 0.0])
    obs, reward, _, _, _ = env.step([0.0, 0.0])
    assert reward == pytest.approx(-math.sqrt(2.0))
    assert obs.shape == (10,) and obs[-2:] == pytest.approx([1.0, -1.0])


def test_energy_is_five_upright_and_still():
    names = load("s01_swing_up.py")
    assert names["energy"](0.0, 0.0) == pytest.approx(5.0)
    assert names["energy"](np.pi, 0.0) == pytest.approx(-5.0)


def soft_update_moves_by_tau(names):
    net, target = torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)
    with torch.no_grad():
        for p in net.parameters():
            p.fill_(1.0)
        for p in target.parameters():
            p.fill_(0.0)
    names["soft_update"](net, target)
    return all(torch.allclose(p, torch.full_like(p, names["TAU"])) for p in target.parameters())


def test_soft_update_moves_tau_of_the_way():
    assert soft_update_moves_by_tau(load("s03_ddpg.py"))
    mutant = load("s03_ddpg.py", [("p_target.mul_(1 - TAU).add_(TAU * p)", "p_target.mul_(TAU).add_((1 - TAU) * p)")])
    assert not soft_update_moves_by_tau(mutant)


def target_is_min(names):
    agent = names["TD3"](3, 1, 0)
    x2 = torch.randn(64, 4)
    with torch.no_grad():
        both = torch.cat([agent.critic_target(x2), agent.critic2_target(x2)], 1)
        return torch.allclose(agent.target_value(x2), both.min(1).values)


def test_td3_target_is_the_min_of_two_critics():
    assert target_is_min(load("s06_td3.py"))
    old = "        return torch.min(self.critic_target(x2), self.critic2_target(x2))[:, 0]"
    new = "        return (self.critic_target(x2) + self.critic2_target(x2))[:, 0] / 2"
    assert not target_is_min(load("s06_td3.py", [(old, new)]))


def actor_moves(names, updates):
    agent = names["TD3"](3, 1, 0)
    batch = (torch.randn(8, 3), torch.rand(8, 1) * 2 - 1, torch.randn(8), torch.randn(8, 3), torch.zeros(8))
    moved = []
    for _ in range(updates):
        before = [p.clone() for p in agent.actor.parameters()]
        agent.update(*batch)
        moved.append(any(not torch.equal(a, b) for a, b in zip(before, agent.actor.parameters(), strict=True)))
    return moved


def test_td3_moves_the_actor_on_every_other_update():
    assert actor_moves(load("s06_td3.py"), 4) == [False, True, False, True]
    assert actor_moves(load("s05_twin.py"), 4) == [True] * 4


class Const(torch.nn.Module):
    """A critic that ignores its input: one learnable number."""

    def __init__(self, value):
        super().__init__()
        self.c = torch.nn.Parameter(torch.tensor([value]))

    def forward(self, x):
        return self.c.expand(len(x), 1)


def critic_after_one_step(names, terminated):
    agent = names["DDPG"](3, 1, 0)
    agent.critic, agent.critic_target = Const(0.0), Const(-4.0)
    agent.critic_opt = torch.optim.SGD(agent.critic.parameters(), lr=0.25)  # c <- c - 0.5 (c - y) = y / 2
    agent.update(torch.zeros(1, 3), torch.zeros(1, 1), torch.tensor([1.0]), torch.zeros(1, 3), torch.tensor([terminated]))
    return agent.critic.c.item()


def test_ddpg_critic_regresses_on_the_target_network():
    names = load("s03_ddpg.py")
    assert critic_after_one_step(names, 0.0) == pytest.approx((1.0 + 0.99 * -4.0) / 2)
    assert critic_after_one_step(names, 1.0) == pytest.approx(0.5)
    old = "            y = r + GAMMA * (1 - terminated) * self.critic_target(torch.cat([s2, a2], 1))[:, 0]"
    mutant = load("s03_ddpg.py", [(old, old.replace(" * (1 - terminated)", ""))])
    assert critic_after_one_step(mutant, 1.0) != pytest.approx(0.5)


def test_squash_correction_is_stable_and_right():
    names = load("s07_squash.py")
    u = torch.tensor([-3.0, -0.5, 0.0, 0.7, 2.5], dtype=torch.float64)
    assert torch.allclose(names["squash_correction"](u), torch.log(1 - torch.tanh(u) ** 2))
    assert torch.isfinite(names["squash_correction"](torch.tensor(30.0)))


def log_prob_is_right(names):
    agent = names["SAC"](3, 1, 0)
    s = torch.randn(256, 3)
    torch.manual_seed(1)
    a, logp = agent.sample(s)
    mean, log_std = agent.actor(s).chunk(2, -1)
    dist = torch.distributions.TransformedDistribution(
        torch.distributions.Normal(mean, log_std.clamp(-5, 2).exp()), [torch.distributions.TanhTransform()])
    inside = (a.abs() < 0.999)[:, 0]
    return torch.allclose(logp[inside], dist.log_prob(a).sum(-1)[inside], atol=1e-3)


def test_sac_log_prob_matches_a_tanh_transformed_normal():
    assert log_prob_is_right(load("s08_sac.py"))
    old = "        logp = torch.distributions.Normal(mean, std).log_prob(u) - squash_correction(u)"
    assert not log_prob_is_right(load("s08_sac.py", [(old, old.replace(" - squash_correction(u)", ""))]))


def test_temperature_rises_when_entropy_is_below_target():
    names = load("s09_auto_alpha.py")
    agent = names["SAC"](3, 1, 0)
    agent.target_entropy = 50.0  # far above any entropy the policy can have
    batch = (torch.randn(16, 3), torch.rand(16, 1) * 2 - 1, torch.randn(16), torch.randn(16, 3), torch.zeros(16))
    agent.update(*batch)
    assert agent.alpha > 1.0
    agent = names["SAC"](3, 1, 0)
    agent.target_entropy = -50.0
    agent.update(*batch)
    assert agent.alpha < 1.0


def test_probe_discounts_an_endless_future():
    names = load("s04_bias.py")

    class Still:  # an actor that never pushes
        def act(self, obs):
            return np.zeros((len(obs), 1), np.float32)
        critic = staticmethod(lambda x: torch.zeros(len(x), 1))

    class Buffer:
        s, size = np.array([[1.0, 0.0, 0.0]] * 4, np.float32), 4  # upright and still: cost 0 for ever
    q, truth = names["probe"](Still(), Buffer(), n=4, horizon=600)
    assert q == 0.0 and truth == pytest.approx(0.0, abs=1e-9)
