"""Exercise 8: command only the goals in the left three columns; test on the right three."""
from _load import load

ns = load("s02_every_goal.py")
SIZE = ns["SIZE"]
left = [g for g in range(SIZE * SIZE) if g % SIZE < 3]
right = [g for g in range(SIZE * SIZE) if g % SIZE > 3]
for every in (False, True):
    Q, first = ns["train"](left, 20_000, every_goal=every)
    print(f"every_goal {every!s:5s}: left goals solved {(first[left] >= 0).sum()} of {len(left)}; right goals solved "
          f"{(first[right] >= 0).sum()} of {len(right)}; right-goal table entries ever updated "
          f"{int((Q[right] != 0).any((1, 2)).sum())} of {len(right)}")
