"""Planning in the latent space: at every step, the cross-entropy method over 15 torques,
scored by the reward head on imagined latents; the swing-up from five starts at the bottom,
against random torques."""
import numpy as np
import plan
from lab.rl_control import swing
from models import trained_world

world = trained_world("stochastic")
runs = [plan.run(world, start, k) for k, start in enumerate(plan.STARTS)]   # as swing_up
returns = [r[0] for r in runs]
print("planner from pictures:", " ".join(f"{r:7.1f}" for r in returns),
      f" mean {np.mean(returns):.1f}")
print("its last 20 steps, mean reward:", " ".join(f"{r[3][-20:].mean():6.2f}" for r in runs))
rng, randoms = np.random.default_rng(0), []
for start in plan.STARTS:
    state, total = np.array(start), 0.0
    for _ in range(100):
        state, reward = swing(state, rng.uniform(-2, 2))
        total += reward
    randoms.append(total)
print(f"random torques: mean {np.mean(randoms):.1f}")
