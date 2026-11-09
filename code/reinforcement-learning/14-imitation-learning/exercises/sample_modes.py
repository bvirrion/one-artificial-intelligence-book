"""Exercise 8: the mixture's mode weights near the rock, and a car that draws its mode at every step."""
import numpy as np
import torch
from _load import load

ns = load("s11_modes.py")
states, actions = ns["record"](range(40))
mixture = ns["Mixture"](states, actions)
for ahead in (0.8, 0.6, 0.3):
    with torch.no_grad():
        out = mixture.net(mixture.inputs(np.array([[0.0, 0.0, 0.0, ahead]])))[0]
    weights = torch.softmax(out[:2], 0)
    print(f"centre, rock {100 * ahead:.0f} steps ahead: weights {weights[0]:.2f} {weights[1]:.2f}, "
          f"means {out[2]:+.3f} {out[3]:+.3f}")
rng = np.random.default_rng(0)


def sampled(obs):
    """Draw a mode by its weight at every step, and follow its mean."""
    with torch.no_grad():
        out = mixture.net(mixture.inputs(np.atleast_2d(obs)))[0]
    k = rng.choice(2, p=torch.softmax(out[:2], 0).numpy())
    return float(out[2 + k])


runs = [ns["drive"](sampled, road) for road in range(100, 120)]
sides = [np.sign(s[ns["ROCK"], 0]) for _, s, off in runs if not off]
print(f"a mode drawn at every step: crashes on {sum(off for *_, off in runs)} of 20; "
      f"passes left {sides.count(-1.0)}, right {sides.count(1.0)}")
