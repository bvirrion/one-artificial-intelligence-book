"""The fix: clip DDIM's estimate of the clean chunk at every step to the range the actions
can take, 1.5 times the top speed, so that one bad division cannot throw the sample away.
10, 5 and 2 steps, timed per query on this laptop."""
from policies import trained
from rollout import Clipped, evaluate

policy = trained("diffusion", horizon=8, steps=6000)
for steps in (10, 5, 2):
    run = evaluate(Clipped(policy, steps), range(1000, 1050), execute=4)
    print(f"DDIM, {steps:2d} steps, clipped: success {run.success.mean():.0%}, "
          f"hit {run.hit.mean():.0%}, {run.query_seconds * 1000:.2f} ms per query")
