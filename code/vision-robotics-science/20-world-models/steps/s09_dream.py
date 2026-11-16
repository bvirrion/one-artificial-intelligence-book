"""An actor and a critic trained only in imagination (cached): rollouts of 15 steps the world
model dreams from recorded latents. The actor alone on the true pendulum, against the
planner."""
import time

import dream
import numpy as np
import plan
from models import trained_world

world = trained_world("stochastic")
actor = dream.trained_actor()
print(f"actor trained in {actor.report['seconds'] / 60:.1f} min; imagined return per rollout "
      f"{actor.report['imagined']:.1f}")
begin = time.perf_counter()
returns = dream.swing_up(actor, world)
took = time.perf_counter() - begin
print(f"actor:   swing-up return {np.mean(returns):7.1f}, {took:.1f} s")
begin = time.perf_counter()
returns = plan.swing_up(world)
took = time.perf_counter() - begin
print(f"planner: swing-up return {np.mean(returns):7.1f}, {took:.1f} s")
