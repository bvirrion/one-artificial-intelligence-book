import textwrap

from runner import todo
from world import StepFailed, World


def show(label, steps):
    print(textwrap.fill(", ".join(steps), 88, initial_indent=f"{label}: ",
                        subsequent_indent="    "))


world = World(4, seed=0)
print("dependencies:", world.deps)
show(f"{len(world.steps())} steps", world.steps())
try:
    world.do("build m02")
except StepFailed as e:
    print("out of order ->", e)
notes = {"done": {}, "changed": {}}
for a in world.steps()[:6]:
    world.do(a)
    notes["done"][a] = world.clock
show("after 6 steps, left", todo(world, notes))
world.version["m01"] += 1  # m01's source changes under the agent
notes["changed"]["m01"] = world.clock
show("after m01 changed, left", todo(world, notes))
