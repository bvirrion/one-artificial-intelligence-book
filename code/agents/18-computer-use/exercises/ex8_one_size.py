"""Exercise 8: a grounder trained on screens of one size only, tested on every size."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import grounder  # noqa: E402
from s05_size import SIZES, accuracy  # noqa: E402

SCALE = 0.5
mixed = grounder.train(SCALE)
plain_scene = grounder.scene
grounder.scene = lambda seed, size=None: plain_scene(seed, size or 1.0)
one_size = grounder.train(SCALE)
grounder.scene = plain_scene
print("row height, px      " + "".join(f"{18 * s:>6.0f}" for s in SIZES))
for name, net in (("trained on all sizes", mixed), ("trained on size 1.0 ", one_size)):
    print(name + "".join(f"{accuracy(net, SCALE, s):>6.2f}" for s in SIZES))
