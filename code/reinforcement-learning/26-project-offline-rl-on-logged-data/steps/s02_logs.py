import numpy as np
import torch
from lab.rl_control import CartPole
from lab.rl_stats import bootstrap_ci


def accept(chosen, naive, log_mean, naive_should_fail):
    """The acceptance test, written before any method: the chosen policy's true returns (one per evaluation episode)
    must average at least the log's mean return; where the audit predicts that the naive method fails, the chosen
    policy's 95% interval must also lie above the naive method's."""
    ok = float(np.mean(chosen)) >= log_mean
    if naive_should_fail:
        ok = ok and bootstrap_ci(chosen, stat=np.mean)[0] > bootstrap_ci(naive, stat=np.mean)[1]
    return ok


def controller(state, rng, noise):
    """A hand-written balancer: push toward the side the pole leans to; with chance noise, a random push instead."""
    if rng.random() < noise:
        return int(rng.integers(2))
    x, speed, angle, spin = state
    return int(angle + 0.5 * spin + 0.05 * x + 0.1 * speed > 0)


def make_log(noise, seed, size=10_000):
    """Whole episodes of the controller until the log holds at least size transitions. Episode e starts from reset
    seed 1000 * seed + e; evaluation uses seeds from 10,000 on, never seen in a log. Returns the log, each episode's
    return, and the start states."""
    env, rng, rows, returns, starts = CartPole(), np.random.default_rng(seed), [], [], []
    while len(rows) < size:
        s, done, total = env.reset(seed=1000 * seed + len(returns)), False, 0.0
        starts.append(s)
        while not done:
            a = controller(s, rng, noise)
            s2, r, terminated, truncated, _ = env.step(a)
            rows.append((s, a, r, s2, terminated))
            s, done, total = s2, terminated or truncated, total + r
        returns.append(total)
    log = [torch.tensor(np.array(x), dtype=torch.float32) for x in zip(*rows, strict=True)]
    return log, np.array(returns), torch.tensor(np.array(starts), dtype=torch.float32)


LOGS = {"random": (1.0, 1), "medium": (0.5, 2), "expert": (0.05, 3)}


for name, (noise, seed) in LOGS.items():
    log, returns, _ = make_log(noise, seed)
    q = np.percentile(returns, [25, 50, 75])
    print(f"{name:6s} (noise {noise}): {len(returns)} episodes, {len(log[1]):,} transitions, "
          f"{int(log[4].sum())} terminal; return mean {returns.mean():.1f}, "
          f"quartiles {q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f}")
