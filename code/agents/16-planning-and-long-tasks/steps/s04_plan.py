from runner import run
from world import World

world = World(13, seed=0, changes={30: "m02"})  # m02's source changes at step 30
result = run(world, budget=200)
print(f"plan once, run it: {result['end']} after {result['steps']} steps; "
      f"the agent read {result['notes']['changed']}")
stale = [a for a in world.steps() if world.stale(a)]
print(f"the release is right: {world.released()}; stale: {', '.join(stale[:4])}, ...")

runs = [run(World(13, seed=s, drift=0.01), budget=200) for s in range(400)]
right = sum(r["right"] for r in runs)
print(f"41 steps, a source changes one step in 100: right {right} of 400; "
      f"every run ended 'plan done'")
assert all(r["end"] == "plan done" for r in runs)
