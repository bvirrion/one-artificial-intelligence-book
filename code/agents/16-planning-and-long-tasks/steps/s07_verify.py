from runner import run
from world import World

print("41 steps, error 0.05, replanning; a check after each step costs 0.2 of a step")
print("recall  right of 400  steps a run")
for recall in (0.0, 0.5, 0.9, 1.0):
    runs = [run(World(13, seed=s, error=0.05), budget=400, replan=True,
                verify=(recall, 0.2), seed=s) for s in range(400)]
    steps = sum(r["steps"] for r in runs) / 400
    print(f"{recall:6.1f}  {sum(r['right'] for r in runs):12}  {steps:11.1f}")
