"""The shortcut: demonstrations whose start is always within 20 cm of the instructed block.
The model fine-tuned on them, tested on such starts and on starts anywhere."""
import numpy as np
import rollout
import vla

model = vla.trained(near=True)
for near in (True, False):
    runs = rollout.episodes(model, vla.SEEN, near=near)
    nearest = np.mean([r.moved_most[0] == r.nearest for r in runs])
    name = "near the block" if near else "anywhere"
    print(f"starts {name:14s}: {rollout.rate(runs):.0%} succeed; the block nearest the "
          f"start moved most in {nearest:.0%}")
