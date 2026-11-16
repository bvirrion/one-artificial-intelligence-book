"""Planning in a world model's latent space: the cross-entropy method of Book 4 ch. 18 over
sequences of torques, each scored by the reward head on the latents the model imagines.

    best(world, two, generator, horizon=15) -> (torques (horizon,), predicted return)
    run(world, start, seed, steps=100) -> real return, the pictures seen, torques, rewards
    swing_up(world) -> real returns from five starts near the bottom
    collect(world, n, seed, distract=False) -> episodes shaped like pendpix.record's
"""
import numpy as np
import pendpix
import torch
from lab.rl_control import MAX_TORQUE, swing

STARTS = [(np.pi + a, 0.0) for a in (-0.2, -0.1, 0.0, 0.1, 0.2)]     # near the bottom


def best(world, two, generator, horizon=15, candidates=200, iterations=5, top=20):
    """The torque sequence the model rates highest from the two pictures `two`."""
    with torch.no_grad():
        z = world.posterior(torch.as_tensor(two)[None])[0].expand(candidates, -1)
        mean, std = torch.zeros(horizon), torch.full((horizon,), MAX_TORQUE)
        for _ in range(iterations):
            noise = torch.randn((candidates, horizon), generator=generator)
            torques = (mean + std * noise).clamp(-MAX_TORQUE, MAX_TORQUE)
            score = world.reward(world.imagine(z, torques))[..., 0].sum(1) * 10
            elite = torques[score.topk(top).indices]
            mean, std = elite.mean(0), elite.std(0) + 0.05
        promised = world.reward(world.imagine(z[:1], mean[None]))[0].sum() * 10
        return mean.numpy(), float(promised)


def run(world, start, seed, steps=100, horizon=15, distract=False):
    """One episode on the true pendulum, replanning each step from the last two pictures."""
    g, rng = torch.Generator().manual_seed(seed), np.random.default_rng(seed)
    state = np.array(start, float)
    back = pendpix.squares(1, steps + 1, rng)[0] if distract else None

    def look(s, t):
        p = pendpix.picture(s[0])
        return p if back is None else np.maximum(p, back[t]).astype(np.float32)

    seen, torques, rewards = [look(state, 0)], [], []
    state, _ = swing(state, 0.0)
    seen.append(look(state, 1))
    for t in range(steps):
        torque = float(best(world, np.stack(seen[-2:]), g, horizon)[0][0])
        state, reward = swing(state, torque)
        seen.append(look(state, t + 2))
        torques.append(torque)
        rewards.append(float(reward))
    return float(np.sum(rewards)), np.stack(seen), np.array(torques), np.array(rewards)


def swing_up(world, horizon=15, distract=False):
    return [run(world, s, k, horizon=horizon, distract=distract)[0]
            for k, s in enumerate(STARTS)]


def collect(world, n, seed, distract=False, steps=100):
    """n episodes of the planner from random starts, with a little noise on its torques."""
    rng = np.random.default_rng(seed)
    out = {"pictures": [], "torques": [], "rewards": []}
    for k in range(n):
        start = rng.uniform([-np.pi, -1.0], [np.pi, 1.0])
        _, seen, torques, rewards = run(world, start, seed * 100 + k, steps,
                                        distract=distract)
        out["pictures"].append(seen[1:])
        out["torques"].append(torques)
        out["rewards"].append(rewards)
    return {k: np.stack(v).astype(np.float32) for k, v in out.items()}
