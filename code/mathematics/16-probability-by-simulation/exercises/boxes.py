"""Three boxes: gold-gold, gold-silver, silver-silver. You draw a gold coin. What is the other coin?"""
import numpy as np


def run(n=1_000_000, seed=0):
    rng = np.random.default_rng(seed)
    box = rng.integers(3, size=n)
    side = rng.integers(2, size=n)
    coins = np.array([[1, 1], [1, 0], [0, 0]])
    seen = coins[box, side]
    other = coins[box, 1 - side]
    return other[seen == 1].mean()


if __name__ == "__main__":
    print("P(other is gold | drew gold):", round(run(), 4), " 2/3 =", round(2 / 3, 4))
