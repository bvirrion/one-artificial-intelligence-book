"""Exercise 8: AI feedback from a critic whose verdicts are each wrong with probability e, independently, on a pair
of replies that differ in one principle only (the other two kept by both). The probability that the label is right,
given that it is not a tie: simulated on 200,000 pairs, against the exact sum over the critic's verdicts."""
from itertools import product

from lab.principles import n_codes, noisy_critic


def exact(e):
    """The faulty reply's verdict on its fault, the clean reply's on it, and two more verdicts each on clean codes."""
    right = decided = 0.0
    for x, z, y1, y2, w1, w2 in product((0, 1), repeat=6):
        p = ((1 - e) if x else e) * (e if z else 1 - e)
        for v in (y1, y2, w1, w2):
            p *= e if v else 1 - e
        a, b = x + y1 + y2, z + w1 + w2
        if a != b:
            decided += p
            right += p * (a > b)
    return right / decided, decided


for e in (0.1, 0.2, 0.33, 0.5):
    critic = noisy_critic(e, "independent", seed=1)
    right = decided = 0
    for _ in range(200_000):
        a, b = n_codes(critic("3+4=?", "Sure! 7.")), n_codes(critic("3+4=?", "7."))  # differ in "brief" only
        if a != b:
            decided += 1
            right += b < a
    acc, dec = exact(e)
    print(f"e = {e:<4}  simulated {right / decided:.4f} (decided {decided / 200_000:.4f})"
          f"   exact {acc:.4f} ({dec:.4f})")
