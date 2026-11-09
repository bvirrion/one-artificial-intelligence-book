import numpy as np


def random_search(correct, A, rng):
    """Episodes a uniformly random policy needs to open the lock: one right action per state, a wrong one ends the
    episode."""
    episodes = 0
    while True:
        episodes += 1
        for right in correct:
            if rng.integers(A) != right:
                break
        else:
            return episodes


def systematic(correct, A):
    """Episodes a searcher needs that replays what it knows and, at the first state it does not know, tries the next
    untried action. It never tries a wrong action twice."""
    episodes, known, tried = 0, 0, 0
    while known < len(correct):
        episodes += 1
        while known < len(correct) and tried == correct[known]:  # the try was right: the next state is the frontier
            known, tried = known + 1, 0
        if known < len(correct):
            tried += 1
    return episodes


rng, A = np.random.default_rng(0), 3
print(f"A = {A}; episodes to open the lock, random policy over 400 locks, systematic searcher over 10,000")
for H in range(1, 8):
    locks = [rng.integers(A, size=H) for _ in range(400)]
    rand = np.mean([random_search(c, A, rng) for c in locks])
    syst = np.mean([systematic(rng.integers(A, size=H), A) for _ in range(10_000)])
    print(f"H = {H}: random {rand:7.1f} (A^H = {A**H:4d}); systematic {syst:5.2f} (H (A - 1) / 2 + 1 = "
          f"{H * (A - 1) / 2 + 1:.1f})")
