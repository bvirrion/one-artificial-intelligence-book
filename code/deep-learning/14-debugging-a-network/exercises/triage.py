"""Triage: which check flags which bug, and the expected cost of finding a bug with checks run in a given order.

Reads the symptom table that steps/s15_symptoms.py printed (outputs/s15_symptoms.txt). A check flags a run when:
  first loss    the first loss is more than 0.5 from ln 10
  look          fewer than half of a batch's labels match the nearest class mean
  gradients     a weight layer is missing, or the smallest weight-gradient norm is under a tenth or over ten
                times the healthy one
  one batch     200 steps on one batch leave the loss above 0.01
  train, test   after training, the training loss is 10 % above the healthy one, the test accuracy 2 points
                below it, or two evaluations disagree
Costs are in training steps of one batch: a forward and backward pass is 1, an evaluation of the test set 52.
"""
import itertools
import math
import statistics
from pathlib import Path

TABLE = Path(__file__).resolve().parent.parent / "outputs" / "s15_symptoms.txt"
COSTS = {"first loss": 1, "look": 1, "gradients": 1, "one batch": 200, "train, test": 320 + 2 * 52}
rows = {}
for line in TABLE.read_text(encoding="utf8").splitlines()[2:]:
    name, values = line[:15].strip(), line[15:].split()
    rows[name] = [float(v) for v in values]
healthy = rows.pop("healthy")


def flags(first, batch, low, layers, match, train, test, again):
    return {"first loss": abs(first - math.log(10)) > 0.5, "look": match < 32,
            "gradients": layers < healthy[3] or not 0.1 < low / healthy[2] < 10, "one batch": batch > 0.01,
            "train, test": train > 1.1 * healthy[5] or test < healthy[6] - 0.02 or test != again}


def cost(order, flagged):
    """The cost of running checks in this order until one flags; a bug no check flags costs them all."""
    total = 0
    for check in order:
        total += COSTS[check]
        if flagged[check]:
            return total
    return total


found = {name: flags(*values) for name, values in rows.items()}
print("bug              " + "  ".join(f"{c:>11s}" for c in COSTS))
for name, flagged in found.items():
    print(f"{name:16s} " + "  ".join(f"{'flag' if flagged[c] else '.':>11s}" for c in COSTS))
orders = {"ladder": ("first loss", "one batch", "gradients", "look", "train, test"),
          "cheapest first": ("first loss", "look", "gradients", "one batch", "train, test"),
          "train first": ("train, test", "first loss", "look", "gradients", "one batch")}
for label, order in orders.items():
    costs = [cost(order, flagged) for flagged in found.values()]
    print(f"{label:15s} mean cost {statistics.mean(costs):6.1f}   per bug {costs}")
every = {order: statistics.mean(cost(order, f) for f in found.values()) for order in itertools.permutations(COSTS)}
best, worst = min(every, key=every.get), max(every, key=every.get)
print(f"random order    mean cost {statistics.mean(every.values()):6.1f}")
print(f"best order      mean cost {every[best]:6.1f}   {', '.join(best)}")
print(f"worst order     mean cost {every[worst]:6.1f}   {', '.join(worst)}")
