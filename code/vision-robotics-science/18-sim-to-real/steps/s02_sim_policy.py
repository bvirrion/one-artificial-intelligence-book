"""A SAC policy trained in 'sim' only, then run from the same 100 starts in each
simulator."""
import pair
import sac
from robot import real
from trials import success

policy = sac.trained({})                     # 24,000 decisions in 'sim', cached
for name, params in (("sim", pair.sim()), ("real", real())):
    held = success(policy, params)
    print(f"{name:4s}: upright for the last 2.5 s in {held:.0%} of starts")
