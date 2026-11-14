"""Exercise 3: a third level whose requirement cannot be met: at 0.95, stop."""
import _path  # noqa: F401
from s02_commitment import ALERT, OURS, THRESHOLD, Commitment, Level

STOP = Level("critical", 0.95, ("no further training",))
STRICTER = Commitment(OURS.capability, (*OURS.levels, STOP))
everything = set(ALERT + THRESHOLD)  # every safeguard this book can build
for score in (0.75, 0.90, 0.96):
    verdict, missing = STRICTER.decide(score, everything)
    reached = [level.name for level in STRICTER.reached(score)]
    print(f"score {score:.2f}: reached {reached}, {verdict}, missing {missing}")
