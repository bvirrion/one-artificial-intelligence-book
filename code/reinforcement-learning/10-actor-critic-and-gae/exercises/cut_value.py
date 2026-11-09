"""Exercise 5: the value a critic learns if every 500-move episode's cut is treated as a fall."""
import numpy as np

gamma = 0.99
t = np.arange(500)
v = (1 - gamma ** (500 - t)) / (1 - gamma)  # value of the state t moves in, if the cut at 500 is an end
print(f"at move 0 {v[0]:.1f}, at 400 {v[400]:.1f}, at 490 {v[490]:.1f}, at 499 {v[499]:.1f}; mean {v.mean():.1f}")
print(f"truth for a cart that never falls {1 / (1 - gamma):.1f}")
constant = 1 / (1 - gamma * (1 - 1 / 500))  # c = 1 + gamma * c, except on the one move in 500 that is cut
print(f"a constant critic fitted by one-step bootstrapping, one cut in 500 moves: {constant:.1f}")
