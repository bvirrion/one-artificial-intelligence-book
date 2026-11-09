import numpy as np
import torch
from lab.rl_control import VecCartPole
from torch import nn

ENVS, T = 8, 128  # one rollout: 1,024 steps


def layer(inputs, outputs, gain):
    """A linear layer with orthogonal weights of the given gain and zero biases."""
    linear = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(linear.weight, gain)
    nn.init.zeros_(linear.bias)
    return linear


class Agent(nn.Module):
    """Separate actor and critic, two hidden layers of 64 with tanh."""

    def __init__(self, obs_dim=4, n_actions=2):
        super().__init__()
        def body():
            return [layer(obs_dim, 64, np.sqrt(2)), nn.Tanh(), layer(64, 64, np.sqrt(2)), nn.Tanh()]
        self.actor = nn.Sequential(*body(), layer(64, n_actions, 0.01))  # near-uniform at the start
        self.critic = nn.Sequential(*body(), layer(64, 1, 1.0))

    def policy(self, x):
        return torch.distributions.Categorical(logits=self.actor(x))

    def value(self, x):
        return self.critic(x)[..., 0]


def rollout(agent, env, obs):
    """T steps of ENVS environments: the next observation, and a dict of T x ENVS tensors."""
    cols = {k: [] for k in ("obs", "actions", "logp", "values", "rewards", "terminated", "ends", "next_values")}
    for _ in range(T):
        x = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            dist = agent.policy(x)
            a = dist.sample()
            cols["logp"].append(dist.log_prob(a))
            cols["values"].append(agent.value(x))
        obs, r, terminated, truncated, info = env.step(a.numpy())
        with torch.no_grad():  # V of the true next state, even where the environment has restarted
            cols["next_values"].append(agent.value(torch.as_tensor(info["final_obs"], dtype=torch.float32)))
        cols["obs"].append(x)
        cols["actions"].append(a)
        cols["rewards"].append(torch.as_tensor(r, dtype=torch.float32))
        cols["terminated"].append(torch.as_tensor(terminated))
        cols["ends"].append(torch.as_tensor(terminated | truncated))
    return obs, {k: torch.stack(v) for k, v in cols.items()}


torch.manual_seed(0)
agent, env = Agent(), VecCartPole(ENVS, seed=0)
obs, batch = rollout(agent, env, env.reset())
print("one rollout, environment 0: the first observation, then the first three steps of the rest")
for name, x in batch.items():
    head = x[0, 0] if name == "obs" else x[:3, 0]
    first = ", ".join(f"{v:.3f}" if x.is_floating_point() else str(v) for v in head.tolist())
    print(f"  {name:12s} {str(tuple(x.shape)):11s} {first}")
ended = int(batch["ends"].sum())
print(f"episodes ended: {ended}; mean length about {ENVS * T / ended:.1f}")
