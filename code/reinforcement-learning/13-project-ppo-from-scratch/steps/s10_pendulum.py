import numpy as np
import torch
from lab.rl_control import MAX_TORQUE, Pendulum, VecPendulum
from lab.rl_ppo import PPOConfig, gae, ppo_update
from torch import nn

ENVS, T, GAMMA, LAM = 8, 200, 0.99, 0.95  # one rollout: 1,600 steps, an episode in each environment
STEPS, LR = 80_000, 3e-4
SCALE = 1 - GAMMA  # the critic learns returns x 0.01: one that never ends is worth at most 1


def layer(inputs, outputs, gain):
    """A linear layer with orthogonal weights of the given gain and zero biases."""
    linear = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(linear.weight, gain)
    nn.init.zeros_(linear.bias)
    return linear


class Normaliser:
    """Running mean and variance of every observation seen in training; inputs centred, scaled, clipped at 10."""

    def __init__(self, dim):
        self.n, self.mean, self.var = 0, np.zeros(dim), np.ones(dim)

    def update(self, x):  # merge a batch's mean and variance into the running ones
        n, mean, var = len(x), x.mean(0), x.var(0)
        delta, total = mean - self.mean, self.n + n
        self.var = (self.var * self.n + var * n + delta**2 * self.n * n / total) / total
        self.mean, self.n = self.mean + delta * n / total, total

    def __call__(self, x):
        return torch.as_tensor(np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10), dtype=torch.float32)


class Agent(nn.Module):
    """Separate actor and critic, two hidden layers of 64 with tanh; a Gaussian head with one learned std."""

    def __init__(self, obs_dim=3, n_actions=1):
        super().__init__()
        def body():
            return [layer(obs_dim, 64, np.sqrt(2)), nn.Tanh(), layer(64, 64, np.sqrt(2)), nn.Tanh()]
        self.actor = nn.Sequential(*body(), layer(64, n_actions, 0.01))  # near-uniform at the start
        self.critic = nn.Sequential(*body(), layer(64, 1, 1.0))
        self.log_std = nn.Parameter(torch.zeros(n_actions))  # the same in every state

    def policy(self, x):  # a density over the vector of actions: log_prob sums its components
        return torch.distributions.Independent(torch.distributions.Normal(self.actor(x), self.log_std.exp()), 1)

    def value(self, x):
        return self.critic(x)[..., 0]


def rollout(agent, env, obs, norm):
    """T steps of ENVS environments: the next observation, and a dict of T x ENVS tensors."""
    cols = {k: [] for k in ("obs", "actions", "logp", "values", "rewards", "terminated", "ends", "next_values")}
    for _ in range(T):
        norm.update(obs)
        x = norm(obs)
        with torch.no_grad():
            dist = agent.policy(x)
            a = dist.sample()
            cols["logp"].append(dist.log_prob(a))
            cols["values"].append(agent.value(x))
        obs, r, terminated, truncated, info = env.step(MAX_TORQUE * a.clamp(-1, 1).numpy())
        with torch.no_grad():  # V of the true next state, even where the environment has restarted
            cols["next_values"].append(agent.value(norm(info["final_obs"])))
        cols["obs"].append(x)
        cols["actions"].append(a)
        cols["rewards"].append(torch.as_tensor(r, dtype=torch.float32) * SCALE)
        cols["terminated"].append(torch.as_tensor(terminated))
        cols["ends"].append(torch.as_tensor(terminated | truncated))
    return obs, {k: torch.stack(v) for k, v in cols.items()}


def advantages(batch):
    """GAE advantages and the critic's targets, added to the batch: bootstrap at a time limit, not at a fall."""
    batch["advantages"], batch["returns"] = gae(batch["rewards"], batch["values"], batch["next_values"],
                                                batch["terminated"], batch["ends"], GAMMA, LAM)
    return batch


def mean_return(agent, norm, seed, episodes=10):
    """Return of the mean action over episodes of Pendulum, inputs normalised by the training statistics."""
    env, total = Pendulum(), 0.0
    for e in range(episodes):
        obs, over = env.reset(seed * 1000 + e), False
        while not over:
            with torch.no_grad():
                a = agent.actor(norm(obs)).clamp(-1, 1).numpy()
            obs, reward, terminated, truncated, _ = env.step(MAX_TORQUE * a)
            total, over = total + reward, terminated or truncated
    return total / episodes


def train(seed, steps=STEPS, cfg=None, every=10):
    """PPO on 8 pendulums, the learning rate falling linearly to 0. A dashboard row every 10 rollouts."""
    torch.manual_seed(seed)
    agent, env, norm = Agent(), VecPendulum(ENVS, seed), Normaliser(3)
    cfg = cfg or PPOConfig(epochs=10, minibatches=32)
    optimiser = torch.optim.Adam(agent.parameters(), lr=LR, eps=1e-5)
    obs, rollouts, dashboard = env.reset(), steps // (ENVS * T), []
    for i in range(rollouts):
        optimiser.param_groups[0]["lr"] = LR * (1 - i / rollouts)
        obs, batch = rollout(agent, env, obs, norm)
        batch = {k: v.flatten(0, 1) for k, v in advantages(batch).items()}  # T x ENVS -> T * ENVS samples
        stats = ppo_update(agent.policy, agent.value, batch, optimiser, cfg)
        if (i + 1) % every == 0:
            dashboard.append({"steps": (i + 1) * ENVS * T, "return": mean_return(agent, norm, seed), **stats})
    return agent, norm, dashboard


agent, norm, dashboard = train(seed=0)
print("  steps   return  KL      clip   expl.  entropy")
for row in dashboard:
    print(f"{row['steps']:7d}  {row['return']:7.1f}  {row['approx_kl']:6.4f}  {row['clip_fraction']:5.3f}  "
          f"{row['explained_variance']:5.2f}  {row['entropy']:6.3f}")
