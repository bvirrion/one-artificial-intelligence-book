"""Steps per episode in the four rooms, mean of 10 seeds, for primitives only and with the hallway options; and the
map with the option policies of the start's room, for the drawing."""
import numpy as np
from common import load, write_rows

ns = load("s09_discount")
curves = {name: np.array([ns["smdp_q"](opts, seed=seed)[0] for seed in range(10)]).mean(0)
          for name, opts in (("primitives", []), ("options", ns["hallway_options"]()))}
write_rows("rooms.csv", ["episode", "primitives", "options"],
           [[i + 1, curves["primitives"][i], curves["options"][i]] for i in range(len(curves["options"]))])
walls = [[c, 12 - r] for r, row in enumerate(ns["ROOMS"]) for c, ch in enumerate(row) if ch == "#"]
write_rows("walls.csv", ["x", "y"], walls)
arrows = [[ns["CELLS"][s][1], 12 - ns["CELLS"][s][0], *ns["MOVES"][a][::-1]] for k, h, policy in ns["hallway_options"]()
          if k == 0 and h == ns["HALLS"][0] for s, a in policy.items()]
write_rows("option.csv", ["x", "y", "dx", "dy"], [[x, y, dx, -dy] for x, y, dx, dy in arrows])
first = {name: c[:10].mean() for name, c in curves.items()}
print(f"episodes 1-10: primitives {first['primitives']:.1f}, options {first['options']:.1f}; episode 300: "
      f"{curves['primitives'][-1]:.1f} and {curves['options'][-1]:.1f}")
print(f"first episode under 100 steps on the mean curve: primitives "
      f"{1 + int(np.argmax(curves['primitives'] < 100))}, options {1 + int(np.argmax(curves['options'] < 100))}")
