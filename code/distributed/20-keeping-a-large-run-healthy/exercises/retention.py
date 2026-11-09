"""Exercise 3: a checkpoint every c steps, the newest k kept, a fault found d steps after it began. Is a checkpoint
from before the fault still kept, whatever the step the fault began at?"""


def safe(c, k, d):
    for fault in range(c, 10 * c):  # every phase of the fault against the checkpoints
        kept = [s for s in range(0, fault + d + 1, c)][-k:]
        if kept[0] > fault:  # every kept checkpoint was saved after the fault began (a save at `fault` is before it)
            return False
    return True


for c, d in ((25, 3), (25, 60), (100, 60), (100, 250)):
    k = next(k for k in range(1, 50) if safe(c, k, d))
    print(f"every {c:3} steps, found after {d:3}: keep {k}  (formula: ceil(d / c) + 1 = {-(-d // c) + 1})")
