"""Exercise 7: the cost of a decision, by the planner and by the actor, counted in steps of
the transition and timed on one core."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import dream  # noqa: E402
import pendpix  # noqa: E402
import plan  # noqa: E402
import torch  # noqa: E402
from models import trained_world  # noqa: E402

world, actor = trained_world("stochastic"), dream.trained_actor()
two = pendpix.record(n=1, seed=4)["pictures"][0, :2]
g = torch.Generator().manual_seed(0)
print(f"planner: {200 * 15 * 5:,} transition steps a decision")
begin = time.perf_counter()
for _ in range(20):
    plan.best(world, two, g)
print(f"planner: {(time.perf_counter() - begin) / 20 * 1000:.1f} ms a decision")
with torch.no_grad():
    begin = time.perf_counter()
    for _ in range(200):
        actor(world.posterior(torch.as_tensor(two)[None])[0])
print(f"actor:   {(time.perf_counter() - begin) / 200 * 1000:.2f} ms a decision")
print(f"actor's training: {actor.report['seconds']:.0f} s; "
      f"{3000 * 64 * 15:,} imagined steps")
