import json
import sys
from pathlib import Path

import numpy as np
import torch
from lab.rl_control import CartPole, VecCartPole
from lab.rl_ppo import PPOConfig, gae, ppo_update
from lab.runcache import cached_run, fingerprint
from torch import nn

ENVS, T, GAMMA, LAM = 8, 128, 0.99, 0.95  # one rollout: 1,024 steps
STEPS, LR = 300_000, 2.5e-4
SCALE = 1 - GAMMA  # the critic learns returns x 0.01: one that never ends is worth at most 1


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
        cols["rewards"].append(torch.as_tensor(r, dtype=torch.float32) * SCALE)
        cols["terminated"].append(torch.as_tensor(terminated))
        cols["ends"].append(torch.as_tensor(terminated | truncated))
    return obs, {k: torch.stack(v) for k, v in cols.items()}


def advantages(batch):
    """GAE advantages and the critic's targets, added to the batch: bootstrap at a time limit, not at a fall."""
    batch["advantages"], batch["returns"] = gae(batch["rewards"], batch["values"], batch["next_values"],
                                                batch["terminated"], batch["ends"], GAMMA, LAM)
    return batch


def greedy_return(agent, seed, episodes=20):
    """Mean return of the most likely action over episodes of CartPole (at most 500), starts drawn from seed."""
    env, total = CartPole(), 0.0
    for e in range(episodes):
        obs, over = env.reset(seed * 1000 + e), False
        while not over:
            with torch.no_grad():
                a = int(agent.actor(torch.as_tensor(obs, dtype=torch.float32)).argmax())
            obs, reward, terminated, truncated, _ = env.step(a)
            total, over = total + reward, terminated or truncated
    return total / episodes


def critic_check(agent, seed, episodes=100):
    """The critic's mean value at 100 start states, and the mean discounted return the sampled policy earns."""
    env, rng, values, returns = CartPole(), np.random.default_rng(seed), 0.0, 0.0
    for e in range(episodes):
        obs, over, discount = env.reset(seed * 1000 + e), False, 1.0
        with torch.no_grad():
            values += agent.value(torch.as_tensor(obs, dtype=torch.float32)).item() / SCALE
        while not over:
            with torch.no_grad():
                p = agent.policy(torch.as_tensor(obs, dtype=torch.float32)).probs[1].item()
            obs, reward, terminated, truncated, _ = env.step(int(rng.random() < p))
            returns, discount, over = returns + discount * reward, discount * GAMMA, terminated or truncated
    return values / episodes, returns / episodes


def train(seed, steps=STEPS, cfg=None, every=25):
    """PPO on 8 CartPoles, the learning rate falling linearly to 0. A dashboard row every 25 rollouts."""
    torch.manual_seed(seed)
    agent, env, cfg = Agent(), VecCartPole(ENVS, seed), cfg or PPOConfig()
    optimiser = torch.optim.Adam(agent.parameters(), lr=LR, eps=1e-5)
    obs, rollouts, dashboard = env.reset(), steps // (ENVS * T), []
    for i in range(rollouts):
        optimiser.param_groups[0]["lr"] = LR * (1 - i / rollouts)
        obs, batch = rollout(agent, env, obs)
        batch = {k: v.flatten(0, 1) for k, v in advantages(batch).items()}  # T x ENVS -> T * ENVS samples
        stats = ppo_update(agent.policy, agent.value, batch, optimiser, cfg)
        if (i + 1) % every == 0:
            dashboard.append({"steps": (i + 1) * ENVS * T, "greedy": greedy_return(agent, seed), **stats})
    return agent, dashboard



# The acceptance run: ten seeds of about 45 s each, run once by runs/acceptance.py and kept in the cache.
# The run sees this file's text above this line only, with one line changed if it is given a change.
BAR, NEEDED = 475, 8  # the acceptance test of s01
HERE = Path(__file__).resolve().parents[1]
RUN, LAB = HERE / "runs" / "acceptance.py", HERE.parents[1] / "lab"
ABOVE = Path(__file__).read_text().split("\n# The acceptance run")[0]


def acceptance_run(where="", old="", new=""):
    """Ten seeds of train(), each with its greedy return, its critic check and its dashboard, from the cache."""
    stem = "rl13-" + fingerprint(ABOVE, RUN, LAB / "rl_ppo.py", LAB / "rl_control.py", where, old, new)
    cache = cached_run(stem, [sys.executable, str(RUN), __file__, stem, where, old, new], (".json",))
    return json.loads((cache / f"{stem}.json").read_text())


def critic_error(run):
    """How far the critic's value at the start states is from the discounted return the policy earns there."""
    return abs(run["value"] - run["earned"]) / run["earned"]


def accept(runs):
    """The acceptance test, tightened: 8 of 10 seeds reach 475 with a critic within 5% of the truth,
    and on every seed the update moved the policy (an approximate KL that is not exactly zero)."""
    good = sum(run["greedy"] >= BAR and critic_error(run) <= 0.05 for run in runs)
    moved = all(any(row["approx_kl"] > 0 for row in run["dashboard"]) for run in runs)
    return good >= NEEDED and moved


# Two mutants of one line each: the update recomputes the sampling policy's log-probabilities from the current
# policy, and the rollout records a time limit as a fall.
MUTANTS = {"logp_old recomputed": ("lab", 'mb["logp"],', 'dist.log_prob(mb["actions"]).detach(),'),
           "time limit as a fall": ("step", 'cols["terminated"].append(torch.as_tensor(terminated))',
                                    'cols["terminated"].append(torch.as_tensor(terminated | truncated))')}
# Taking it apart: each removal is one line, in the step or in the lab's PPOConfig and Adam's settings.
REMOVALS = {
    "reward scale": ("step", "SCALE = 1 - GAMMA", "SCALE = 1.0"),
    "orthogonal init": ("step", "nn.init.orthogonal_(linear.weight, gain)", "gain  # PyTorch's default weights"),
    "Adam eps 1e-5": ("step", "eps=1e-5", "eps=1e-8"),
    "lr annealing": ("step", "LR * (1 - i / rollouts)", "LR"),
    "GAE (lambda = 1)": ("step", "0.99, 0.95  #", "0.99, 1.0  #"),
    "advantage norm.": ("lab", "normalise_advantages: bool = True", "normalise_advantages: bool = False"),
    "clipping": ("lab", "clip: float = 0.2", "clip: float = 1e9"),
    "entropy bonus": ("lab", "entropy_coef: float = 0.01", "entropy_coef: float = 0.0"),
    "gradient clip": ("lab", "max_grad_norm: float = 0.5", "max_grad_norm: float = 1e9"),
    "minibatches": ("lab", "minibatches: int = 4", "minibatches: int = 1"),
    "epochs": ("lab", "epochs: int = 4", "epochs: int = 1"),
}
print("removed            reach  greedy   mean in   critic  passes")
print("                     475  median  training  error %")
for name, change in {"nothing": ("", "", ""), **REMOVALS}.items():
    runs = acceptance_run(*change)
    during = np.median([np.mean([row["greedy"] for row in run["dashboard"]]) for run in runs])
    print(f"{name:18s} {sum(run['greedy'] >= BAR for run in runs):5d}  {np.median([r['greedy'] for r in runs]):6.1f}  "
          f"{during:8.1f}  {100 * np.median([critic_error(run) for run in runs]):7.1f}  {accept(runs)}")
