import random

from desk import draw
from turn import turn

lat = draw(random.Random(7))  # one turn's tool latencies, seeded
spans = turn(lat)  # the tools called one after another, as the plan lists them
print("span       kind     start     end  seconds")
for name, kind, start, end in spans:
    print(f"{name:10} {kind:6} {start:7.3f} {end:7.3f} {end - start:8.3f}")
total = spans[-1][3]
for kind in ("model", "tool", "glue"):
    took = sum(end - start for _, k, start, end in spans if k == kind)
    print(f"{kind:5}: {took:5.3f} s, {took / total:.3f} of the turn's {total:.3f} s")
