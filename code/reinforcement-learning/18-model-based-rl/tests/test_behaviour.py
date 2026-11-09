"""The model of the change, rollouts, the reward, the planners, the ensemble and Dyna, with the mutants each test
must catch."""
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.rl_control import pendulum_obs, swing

STEPS = Path(__file__).resolve().parents[1] / "steps"
NO_RESIDUAL = ("return x[:, :3] + self.d_mean + self.d_std", "return self.d_mean + self.d_std")
STALE_ROLLOUT = ("x = model(torch.cat([x, torch.from_numpy(actions[:, t])], dim=1))",
                 "x = model(torch.cat([torch.from_numpy(obs), torch.from_numpy(actions[:, t])], dim=1))")
WORST_ELITES = ("best = seqs[np.argsort(score(step, obs, seqs))[-elites:]]", "best = seqs[np.argsort(score(step, obs, seqs))[:elites]]")
ARGMIN = ("best = int(total.argmax())", "best = int(total.argmin())")
ONE_AT_A_TIME = ("queue = list(plan(obs)[:every])", "queue = list(plan(obs)[:1])")
ROWS_PER_ARRAY = ("sample = tuple(x[rows] for x in data)",
                  "sample = tuple(x[rng.integers(len(data[0]), size=len(data[0]))] for x in data)")
OPTIMIST = ('return total.mean(0) if how == "mean" else total.min(0)', 'return total.mean(0) if how == "mean" else total.max(0)')
NO_PLANNING = ("q[ps, pa] += alpha * (pr + gamma * q[ps2].max() * (not pdone) - q[ps, pa])", "pass")


def load(step="s10_dyna.py", edits=()):
    """A step's definitions: its text above its last block, with edits."""
    text = (STEPS / step).read_text(encoding="utf8").rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names


def data(ns, episodes=2, seed=0):
    return ns["collect"](episodes, np.random.default_rng(seed))


def residual_at_zero(ns):
    """With the network's last layer set to zero, the model of the change must return obs + mean change."""
    d = data(ns)
    model = ns["DeltaModel"](d)
    torch.nn.init.zeros_(model.net[-1].weight)
    torch.nn.init.zeros_(model.net[-1].bias)
    x = torch.from_numpy(np.concatenate([d[0][:5], d[1][:5]], axis=1))
    return np.abs(model(x).detach().numpy() - (d[0][:5] + model.d_mean.numpy())).max()


def test_model_of_the_change_adds_to_the_observation():
    assert residual_at_zero(load()) < 1e-6


def test_mutant_without_the_residual_is_caught():
    assert residual_at_zero(load(edits=[NO_RESIDUAL])) > 0.1


class TrueModel(torch.nn.Module):
    def __init__(self, ns):
        super().__init__()
        self.ns = ns

    def forward(self, x):
        return torch.from_numpy(self.ns["true_step"](x[:, :3].numpy(), x[:, 3:].numpy()))


def rollout_gap(ns):
    """A rollout through the true dynamics must reproduce the environment's own trajectory."""
    d = data(ns, 1)
    pred = ns["rollout"](TrueModel(ns), d[0][:1], d[1][None, :20])
    return np.abs(pred[0] - d[2][:20]).max()


def test_rollout_through_the_true_step_matches_the_episode():
    assert rollout_gap(load()) < 1e-4


def test_mutant_rollout_from_the_start_each_time_is_caught():
    assert rollout_gap(load(edits=[STALE_ROLLOUT])) > 0.01


def test_reward_and_true_step_agree_with_the_environment():
    ns = load()
    rng = np.random.default_rng(1)
    state = np.stack([rng.uniform(-np.pi, np.pi, 50), rng.uniform(-8, 8, 50)], axis=1)
    u = rng.uniform(-3, 3, (50, 1))
    obs = pendulum_obs(state).astype(np.float32)
    nxt, reward = swing(state, u[:, 0])
    assert np.allclose(ns["reward"](obs, u), reward, atol=1e-4)
    assert np.allclose(ns["true_step"](obs, u.astype(np.float32)), pendulum_obs(nxt), atol=1e-4)


def shot(ns):
    obs = pendulum_obs(np.array([np.pi, 0.0])).astype(np.float32)
    seq, best = ns["shoot"](ns["true_step"], obs, np.random.default_rng(0), n=50)
    worst = ns["score"](ns["true_step"], obs, np.random.default_rng(0).uniform(-2, 2, (50, 15, 1)).astype(np.float32))
    return best, worst.max(), float(ns["score"](ns["true_step"], obs, seq[None])[0])


def test_random_shooting_keeps_the_best_and_scores_it_honestly():
    best, top, rescored = shot(load())
    assert abs(best - top) < 1e-6 and abs(best - rescored) < 1e-3


def test_mutant_shooting_keeps_the_worst_is_caught():
    best, top, _ = shot(load(edits=[ARGMIN]))
    assert best < top - 1


def cem_gain(ns):
    """CEM's plan against doing nothing, from three states of the hanging rod."""
    gains = []
    for theta in (np.pi, 2.5, -2.0):
        obs = pendulum_obs(np.array([theta, 0.0])).astype(np.float32)
        _, score = ns["cem"](ns["true_step"], obs, np.random.default_rng(0))
        gains.append(score - ns["score"](ns["true_step"], obs, np.zeros((1, 15, 1), np.float32))[0])
    return min(gains)


def test_cem_beats_doing_nothing():
    assert cem_gain(load()) > 0


def test_mutant_cem_refitting_to_the_worst_is_caught():
    assert cem_gain(load(edits=[WORST_ELITES])) < 0


def plans_made(ns, every):
    calls = []

    def plan(obs):
        calls.append(1)
        return np.zeros((15, 1), np.float32)
    ns["episode"](plan, 1000, every)
    return len(calls)


def test_episode_replans_every_m_steps():
    ns = load()
    assert plans_made(ns, 1) == 200 and plans_made(ns, 5) == 40 and plans_made(ns, 15) == 14


def test_mutant_replanning_every_step_is_caught():
    assert plans_made(load(edits=[ONE_AT_A_TIME]), 5) == 200


def ensemble_error(ns):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    train, test = ns["collect"](3, rng), ns["collect"](1, rng)
    models = ns["ensemble"](train, rng, members=2, steps=400)
    return max(float(np.sqrt(((ns["errors"](m, test)[0]) ** 2).mean())) for m in models)


def test_bootstrap_members_fit_the_dynamics():
    assert ensemble_error(load()) < 0.1


def test_mutant_bootstrap_rows_drawn_per_array_is_caught():
    assert ensemble_error(load(edits=[ROWS_PER_ARRAY])) > 0.3


def pessimism(ns):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    models = ns["ensemble"](ns["collect"](1, rng), rng, members=3, steps=50)
    obs = pendulum_obs(np.array([2.0, 0.0])).astype(np.float32)
    seqs = rng.uniform(-2, 2, (20, 15, 1)).astype(np.float32)
    return ns["members_step"](models, "min")(obs, seqs) - ns["members_step"](models, "mean")(obs, seqs)


def test_worst_member_is_never_above_the_mean():
    assert pessimism(load()).max() <= 1e-6


def test_mutant_optimistic_member_is_caught():
    assert pessimism(load(edits=[OPTIMIST])).max() > 0


def dyna_gain(ns):
    env = ns["maze"]()
    plain = [sum(ns["dyna_q"](env, 0, seed, episodes=10)) for seed in range(10)]
    planned = [sum(ns["dyna_q"](env, 20, seed, episodes=10)) for seed in range(10)]
    return np.median(planned) / np.median(plain)


@pytest.mark.parametrize(("edits", "low"), [((), True), ((NO_PLANNING,), False)])
def test_dyna_planning_saves_real_steps(edits, low):
    ratio = dyna_gain(load(edits=edits))
    assert (ratio < 0.6) if low else (ratio > 0.8)


def test_merge_concatenates_every_array():
    ns = load()
    a, b = data(ns, 1, 0), data(ns, 1, 1)
    merged = ns["merge"](a, b)
    assert len(merged) == 4 and all(len(m) == 400 for m in merged)
