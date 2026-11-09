"""Exercise 4: can the expert recover from where the clone goes? Start it off-centre, on 20 roads each."""
from _load import load

ns = load("s08_dagger.py")


def from_state(offset, heading, seed, steps=600):
    """Put the car at offset and heading on road seed, let the expert drive: off the road, and steps to 2 cm."""
    env = ns["Track"](steps)
    env.reset(seed)
    env.offset, env.heading = offset, heading
    obs, back = env.obs(), None
    for t in range(steps):
        obs, _, off, truncated, _ = env.step(ns["expert"](obs))
        if back is None and abs(obs[0]) < 0.02:
            back = t + 1
        if off or truncated:
            return off, back
    return False, back


print("the expert started off-centre, heading towards the edge by the angle given, on 20 roads")
for offset in (0.2, 0.5, 0.9):
    for heading in (0.0, 0.2, 0.5):
        runs = [from_state(offset, heading, seed) for seed in range(100, 120)]
        backs = [b for off, b in runs if b is not None]
        print(f"  offset {offset:.1f} m, heading {heading:.1f} rad: off the road on {sum(o for o, _ in runs):2d}; "
              f"back within 2 cm after {min(backs) if backs else '-'} to {max(backs) if backs else '-'} steps")
