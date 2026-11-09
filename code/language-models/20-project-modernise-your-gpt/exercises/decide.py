"""The accept rule of chapter 20 and the greedy procedure that applies it in a given order.

A change made to lower the loss is kept when its mean paired gain over seeds 1-3 is above the floor. A change made to
save memory (SAVES) is kept when its mean paired cost in loss is below the floor.
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import floor, gains, null_gains  # noqa: E402

ORDER = ("rmsnorm", "swiglu", "tie", "rope", "gqa")
SAVES = {"gqa": "key-value cache", "tie": "parameters"}


def keep(change, mean_gain, threshold):
    if mean_gain > threshold:
        return True
    return change in SAVES and -mean_gain < threshold


def greedy(order=ORDER, threshold=None, recipe="grid"):
    """[(change, mean gain, kept)] in order, and the final set."""
    threshold = floor(null_gains()) if threshold is None else threshold
    kept, steps = (), []
    for change in order:
        g = statistics.mean(gains(kept + (change,), kept, recipe=recipe))
        steps.append((change, g, keep(change, g, threshold)))
        if steps[-1][2]:
            kept = kept + (change,)
    return steps, kept
