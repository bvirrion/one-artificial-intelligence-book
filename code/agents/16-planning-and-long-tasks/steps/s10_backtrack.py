import copy

from runner import run
from world import World


def attempt(world, every, budget):
    """Run in spans of `every` steps; after each span a check finds whether some step of it
    went wrong, not which; a span that fails goes back to the last verified notes. every=None:
    one check, of the release, at the end; a failure starts again from nothing."""
    notes, used = {"done": {}, "changed": {}}, 0
    verified = copy.deepcopy(notes)
    while used < budget:
        since = max(verified["done"].values(), default=0)
        result = run(world, every or budget, replan=True, notes=notes)
        used += result["steps"] + 1  # the check costs a step
        span = [a for a, t in notes["done"].items() if t > since]
        if all(world.record[a][2] for a in span):
            verified = copy.deepcopy(notes)
            if result["end"] == "plan done":
                return world.released(), used
        else:  # a wrong turn somewhere in the span: back to the last verified state
            notes = copy.deepcopy(verified)
    return False, used


print("41 steps, error 0.05, budget 200; 400 runs")
for every in (None, 20, 10, 5):
    runs = [attempt(World(13, seed=s, error=0.05), every, 200) for s in range(400)]
    print(f"check every {every!s:4} steps: right {sum(r for r, _ in runs):3} of 400, "
          f"{sum(u for _, u in runs) / 400:6.1f} steps a run")
