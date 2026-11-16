"""The loop of Book 4 ch. 18, from pixels: the planner collects 20 episodes with the model,
the model is refitted on everything collected so far (cached), twice."""
import numpy as np
import plan
from models import trained_world

for rounds in (0, 1, 2):
    world = trained_world("stochastic", rounds=rounds)
    returns = plan.swing_up(world)
    print(f"round {rounds}: {200 + 20 * rounds} episodes, swing-up return "
          f"{np.mean(returns):7.1f} (worst {min(returns):.1f})")
