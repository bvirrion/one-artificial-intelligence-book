"""A planted label bug: in the test set's large coloured objects, one true box in 20 is
moved 3 pixels right, as a careless annotation tool might. The slice's mAP at IoU 0.5 and
0.75, with clean and with bugged labels."""
import numpy as np
from smalldet import detect, slice_ap, test_set, trained

test = test_set()
found = detect(trained(), test)
rng = np.random.default_rng(0)
bugged, moved = test_set(), 0
for s in bugged:
    if s.slice["size"] == "large" and s.slice["colour"] == "colour":
        hit = rng.random(len(s.boxes)) < 0.05
        s.boxes[hit] += np.array([3, 0, 3, 0], np.float32)
        moved += int(hit.sum())
print(f"true boxes moved: {moved}")


def keep(s):
    return s.slice["size"] == "large" and s.slice["colour"] == "colour"


for threshold in (0.5, 0.75):
    for name, scenes in (("clean", test), ("bugged", bugged)):
        ap, (lo, hi) = slice_ap(found, scenes, keep, threshold, boots=100)
        print(f"IoU {threshold}: {name:>6} labels, mAP {ap:.3f} ({lo:.3f} to {hi:.3f})")
