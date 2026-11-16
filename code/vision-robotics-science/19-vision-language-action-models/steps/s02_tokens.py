"""Action tokens: each axis of the action becomes one of 64 bins. How far is a bin's centre
from the action it stands for, and do demonstrations still succeed replayed through the
bins?"""
import numpy as np
import vla
from pushworld import REACH, Scene, demonstrate

BINS = 64
actions = vla.demos()["actions"]
tokens = vla.tokenise(actions, BINS)
error = np.abs(vla.detokenise(tokens, BINS) - actions)[:, :2] * REACH * 100
print(f"{BINS} bins of {2 * REACH / BINS * 100:.2f} cm/s; {actions[0]} -> tokens {tokens[0]}")
print(f"error of a binned velocity: mean {error.mean():.3f}, worst {error.max():.3f} cm/s")
done = []
for k in range(200):
    pair = vla.SEEN[k % len(vla.SEEN)]
    scene, replay = Scene(k, *pair), demonstrate(k, *pair)[3]
    for token in vla.tokenise(replay, BINS):
        scene.move(vla.detokenise(token, BINS))
    done.append(scene.success())
print(f"the first 200 demonstrations replayed through the bins: {np.mean(done):.1%} succeed")
