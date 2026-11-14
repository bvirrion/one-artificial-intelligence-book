"""How the target agreement sets the cost: the label is the majority of k raters, each right
with probability p, so more raters per item buy a more reliable label."""
from math import comb

ITEMS = 50_000            # every input here is invented
RATERS = 3                # independent ratings per item
MINUTES = 2.0             # per rating
GOLD = 0.10               # extra ratings on items with a known answer, to check the raters
REVIEW = 0.15             # review and management, as a share of the rating cost
HOURLY = (20.0, 60.0)     # cost of a rater-hour to the buyer, low and high


def cost(items, raters, hourly, minutes=MINUTES, gold=GOLD, review=REVIEW):
    hours = items * raters * (1 + gold) * minutes / 60
    return hours, hours * hourly * (1 + review)


def majority_right(k, p):
    """Probability that most of k independent raters (k odd) give the right label."""
    return sum(comb(k, j) * p**j * (1 - p) ** (k - j) for j in range(k // 2 + 1, k + 1))


for p in (0.75, 0.80):
    print(f"each rater right with p = {p}:")
    for k in (1, 3, 5, 7, 9):
        _, total = cost(ITEMS, k, 40.0)
        right = majority_right(k, p)
        print(f"    {k} rater{'s' if k > 1 else ' '}: label right {right:.3f}, "
              f"${total / ITEMS:5.2f} an item")
    need = next(k for k in range(1, 30, 2) if majority_right(k, p) >= 0.9)
    print(f"    fewest raters for 90%: {need}")
