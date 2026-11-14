from runner import run
from world import World

for retries in (None, 3):
    world = World(13, seed=0, blocked={"m05"})  # m05's source was removed upstream
    result = run(world, budget=1000, replan=True, retries=retries)
    print(f"retries={retries}: stopped after {result['steps']} steps, "
          f"{len(result['notes']['done'])} of 41 done")
    print(f"  {result['end']}")
