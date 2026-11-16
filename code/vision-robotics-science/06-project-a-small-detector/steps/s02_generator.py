"""The generator's knobs: every scene draws one value of each of four knobs, so that each
scene belongs to one of 16 cells and to one slice per knob value; the slice is stored with
the scene."""
from collections import Counter

import numpy as np
from smalldet import CELLS, KNOBS, test_set

for knob, values in KNOBS.items():
    print(f"{knob:>10}: {', '.join(f'{v} {values[v]}' for v in values)}")
test = test_set()
print(f"test set: {len(test)} scenes, {sum(len(s.boxes) for s in test)} objects")
for knob, values in KNOBS.items():
    count = Counter(s.slice[knob] for s in test)
    print(f"{knob:>10}: " + ", ".join(f"{v} {count[v]} scenes" for v in values))
cells = Counter(tuple(s.slice.values()) for s in test)
print(f"scenes per cell: {min(cells.values())} to {max(cells.values())},"
      f" over {len(CELLS)} cells")
s = test[0]
print(f"scene 0: slice {s.slice}; objects {[m['shape'] for m in s.meta]};"
      f" occluded shares {np.round([m['occluded'] for m in s.meta], 2).tolist()}")
