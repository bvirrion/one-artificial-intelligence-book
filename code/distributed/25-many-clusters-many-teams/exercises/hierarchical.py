"""Exercise 4: a hierarchical all-reduce across the 35 ms of s05. Each site averages its two ranks, each rank swaps
its site's mean with its partner across the ocean (rank r with r + 2 mod 4), and averages the two: one crossing a
step instead of the ring's six. Measured on this laptop, the delay injected."""
import _path  # noqa: F401
import lab.collectives as col
from wan import SITE, WORLD, mean_of, run


def hierarchical(group, t, **_):
    site = [r for r in range(WORLD) if SITE[r] == SITE[group.rank]]
    mine = mean_of(group, t, site)
    partner = (group.rank + 2) % WORLD
    return (mine + col.exchange(group, partner, mine, partner, mine)) / 2


if __name__ == "__main__":
    rows = [("no delay, ring", *run(0.0)), ("35 ms, ring", *run(0.035))]
    col.all_reduce = hierarchical  # wan.worker calls col.all_reduce; the ranks fork after this line
    rows.append(("35 ms, two levels", *run(0.035)))
    for label, seconds, loss in rows:
        print(f"{label:17s}: {1000 * seconds:6.1f} ms per step, validation loss {loss:.3f}")
