"""Two hundred demonstrations of the push past the obstacle, each going over or under it at
random, and the scripted demonstrator itself on the 50 starts every policy is tested on."""
import numpy as np
from policies import demos
from pushtask import demonstrate

images, states, actions, sides, episodes = demos()
first = np.r_[True, np.diff(episodes) != 0]
print(f"{first.sum()} demonstrations, {len(actions)} decisions, images {images.shape[1:]}; "
      f"over {np.mean(sides[first] > 0):.0%}, under {np.mean(sides[first] < 0):.0%}")
for side, name in ((1, "over"), (-1, "under")):
    v = actions[first & (sides == side)].mean(0)
    print(f"first action going {name:5s}: ({v[0]:+.2f}, {v[1]:+.2f}) m/s")
done = [demonstrate(seed, 1 if seed % 2 else -1)[0].success() for seed in range(1000, 1050)]
print(f"the demonstrator on the 50 test starts: {np.mean(done):.0%} succeed")
