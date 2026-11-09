"""Exercise 6: the penalty game at k = -100 with the temperature cooled faster and slower."""
from _load import load

ns = load("s09_independent.py")
R = ns["penalty_game"](-100)
for decay, plays in ((0.98, 2000), (0.995, 2000), (0.999, 8000), (0.9995, 16000)):
    qa, qb = ns["independent"](R, plays=plays, decay=decay)
    best, middle, miss = ns["outcomes"](qa, qb)
    print(f"temperature x {decay} per play, {plays:,} plays: optimal {best}, middle {middle}, mismatched {miss}; "
          f"A's best outer value {qa[:, [0, 2]].max(1).mean():+.2f} on average")
