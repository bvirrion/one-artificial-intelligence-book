"""Exercise 2: Metropolis acceptance probabilities, with and without Hastings's correction."""
import numpy as np


def main():
    current = -14.5
    plain = [round(min(1.0, np.exp(lq - current)), 4) for lq in (-14.0, -16.0, -20.0)]
    # A proposal that moves right with probability 0.8 and left with 0.2; the proposal goes right.
    hastings = round(min(1.0, np.exp(-16.0 - current) * 0.2 / 0.8), 4)
    return plain, hastings


if __name__ == "__main__":
    print(main())
