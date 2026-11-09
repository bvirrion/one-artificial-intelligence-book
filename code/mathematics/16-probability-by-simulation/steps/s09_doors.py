"""Three doors. The answer depends on how the host chooses."""
import numpy as np

rng = np.random.default_rng(7)
n = 1_000_000
car = rng.integers(3, size=n)
pick = rng.integers(3, size=n)

print("host knows, and always opens a goat")
stay = pick == car
print("  stay wins:  ", round(stay.mean(), 4))
print("  switch wins:", round((~stay).mean(), 4))

print("host opens one of the other two at random")
offset = rng.integers(1, 3, size=n)
opened = (pick + offset) % 3
goat_shown = opened != car
stay = pick == car
print("  games kept, where he happened to show a goat:", round(goat_shown.mean(), 4))
print("  stay wins:  ", round(stay[goat_shown].mean(), 4))
print("  switch wins:", round((~stay)[goat_shown].mean(), 4))
