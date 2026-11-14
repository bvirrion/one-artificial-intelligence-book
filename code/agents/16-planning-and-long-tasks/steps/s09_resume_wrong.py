from runner import run
from world import World

world, log = World(13, seed=0, changes={20: "m02"}), []
run(world, budget=200, replan=True, log=log.append, kill=21)  # logged before each step
print("the log ends:", log[-3:])
believed = {"done": {a: t for t, a in enumerate(log, 1)}, "changed": {}}
second = run(world, budget=200, replan=True, notes=believed)
print(f"resumed from the log: {second['end']} after {second['steps']} more steps")
stale = [a for a in world.steps() if world.stale(a)]
print(f"right: {world.released()}; stale:", stale[:5])
