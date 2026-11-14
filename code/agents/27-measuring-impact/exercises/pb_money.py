"""Weekend problem: did the assistant save money? The holdout's tickets avoided and the
drafts' minutes, at stand-in prices, against what the assistant costs, with intervals; and how
long a holdout makes the sign of the net saving certain."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from chatbot import AGAIN, MINUTES, logs  # noqa: E402
from desk import LAUNCH, WEEKS, desk  # noqa: E402
from lab.evalstats import unpaired_diff  # noqa: E402

PRICE, COST, MONTH = 0.80, 3000, 52 / 12  # an agent's minute; the assistant a month; weeks


def saving(tickets, joined, held, weeks, seed=0):
    """Net saving a month, and its standard error, from a holdout of this many weeks."""
    known = joined < LAUNCH
    rate = tickets[known, LAUNCH:LAUNCH + weeks].sum(1) / weeks
    treated = ~held[known]
    d = unpaired_diff(rate[treated], rate[~treated]).interval  # tickets a customer a week
    handled = int(rate[treated].sum() * weeks)  # tickets the drafts were tried on
    drafted, minutes, reopened = logs(handled, seed)
    total = minutes + reopened * MINUTES * AGAIN
    m = unpaired_diff(total[~drafted], total[drafted]).interval  # minutes saved a ticket
    per_week = -d.estimate * treated.sum() * MINUTES + rate[treated].sum() * m.estimate
    se = math.hypot(d.se * treated.sum() * MINUTES, rate[treated].sum() * m.se)
    return (per_week * PRICE * MONTH - COST, se * PRICE * MONTH,
            -d.estimate * treated.sum(), m.estimate)


print(f"stand-in prices: an agent's minute {PRICE}, the assistant {COST} a month")
LENGTHS = (4, 8, 13, 17, 21, 26, WEEKS - LAUNCH)
run = desk()
for weeks in LENGTHS:
    net, se, avoided, minutes = saving(*run, weeks)
    low, high = net - 1.96 * se, net + 1.96 * se
    print(f"{weeks:2} weeks: {avoided:3.0f} tickets avoided a week, {minutes:.2f} min saved "
          f"a ticket; net {net:4.0f} a month [{low:5.0f}, {high:5.0f}]")
found = {weeks: [] for weeks in LENGTHS}
for seed in range(1, 101):  # the same desk, 100 other draws
    d = desk(seed=seed)
    for weeks in LENGTHS:
        found[weeks].append(saving(*d, weeks, seed)[:2])
for weeks, rows in found.items():
    mean, se = (sum(r[i] for r in rows) / len(rows) for i in (0, 1))
    sure = sum(n - 1.96 * s > 0 for n, s in rows) / len(rows)
    print(f"{weeks:2} weeks, 100 draws: mean net {mean:4.0f} a month, mean se {se:4.0f}; "
          f"lower end above zero in {sure:.2f}")
