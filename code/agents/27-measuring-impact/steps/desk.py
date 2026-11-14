"""A STAND-IN support desk, seeded, its knobs printed: customers who join every week, each
with a ticket rate of its own, a renewal season every winter, and, from launch, an assistant
that answers some questions before they become tickets. GENERATED here, no download."""
import zlib

import numpy as np

WEEKS, LAUNCH = 104, 61  # two years from the first week of January; launch in March, year 2
START, GROWTH = 4000, 0.004  # customers in week 0, and the share added each week
RATE, SHAPE = 0.25, 4  # mean tickets a customer a week out of season; gamma shape
SEASONS = (0.55, 0.40)  # the renewal season's extra share at its peak, early February
EFFECT, HOLDOUT = 0.08, 0.10  # the assistant's true share of tickets; customers held out


def season(weeks, seasons=SEASONS):
    weeks = np.asarray(weeks)
    peak = np.take(seasons, weeks // 52)
    return 1 + peak * np.exp(-0.5 * ((weeks % 52 - 5) / 3) ** 2)


def held_out(customer, share=HOLDOUT):
    """Fixed by a hash of the customer's id: random-looking, and the same on every run."""
    return zlib.crc32(f"holdout:{customer}".encode()) % 1000 < share * 1000


def desk(effect=EFFECT, share=HOLDOUT, seasons=SEASONS, seed=0):
    """tickets[customer, week], the week each customer joined, and who is held out."""
    rng = np.random.default_rng(seed)
    sizes = np.round(START * (1 + GROWTH) ** np.arange(WEEKS)).astype(int)
    joined = np.searchsorted(sizes, np.arange(sizes[-1]), side="right")
    held = np.array([held_out(c, share) for c in range(len(joined))])
    weeks = np.arange(WEEKS)
    mean = rng.gamma(SHAPE, RATE / SHAPE, len(joined))[:, None] * season(weeks, seasons)
    mean = mean * (weeks >= joined[:, None])
    mean = mean * np.where((weeks >= LAUNCH) & ~held[:, None], 1 - effect, 1)
    return rng.poisson(mean), joined, held
