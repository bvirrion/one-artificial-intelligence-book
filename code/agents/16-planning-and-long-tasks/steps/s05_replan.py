from runner import run
from world import World

world = World(13, seed=0, changes={30: "m02"})
result = run(world, budget=200, replan=True)
print(f"replan after each step: {result['end']} after {result['steps']} steps; "
      f"right: {world.released()}")

for replan in (False, True):
    runs = [run(World(13, seed=s, drift=0.01), budget=200, replan=replan) for s in range(400)]
    steps = sum(r["steps"] for r in runs) / 400
    print(f"replan={replan!s:5}  right {sum(r['right'] for r in runs):3} of 400, "
          f"{steps:.1f} steps a run (the task has 41)")
