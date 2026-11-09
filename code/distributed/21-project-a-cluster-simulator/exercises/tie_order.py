"""Exercise 1: a save ends at 2.0 h, and a machine fails at 2.0 h. Which happens first decides whether the segment
counts. The clock's `order` puts the failure first; with equal orders the event added first wins."""
from lab.clustersim import Clock


def first(fail_order, segment_added_first):
    clock = Clock()
    events = [(2.0, "segment ends", 1), (2.0, "machine 7 fails", fail_order)]
    for time, kind, order in events if segment_added_first else events[::-1]:
        clock.at(time, kind, order=order)
    return clock.next()[0]


for fail_order in (0, 1):
    for added_first in (True, False):
        print(f"failure order {fail_order}, segment added {'first' if added_first else 'second'}: "
              f"{first(fail_order, added_first)} first")
