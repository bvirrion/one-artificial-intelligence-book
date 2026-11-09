"""Exercise 7: a long run finished in segments under a time limit: how many, and how long it takes."""
import math


def plan(work, limit, startup, lead, queue):
    """Hours of training `work`, a limit per job, a startup and a warning lead per segment, a wait between: the number
    of segments, the hours from the first start to the end, and the useful hours of a full segment."""
    useful = limit - startup - lead
    n = math.ceil(work / useful)
    return n, work + n * (startup + lead) + (n - 1) * queue, useful


if __name__ == "__main__":
    for limit in (24, 48, 72):
        n, wall, useful = plan(work=30 * 24, limit=limit, startup=0.25, lead=1 / 6, queue=2)
        print(f"limit {limit} h: {useful:.2f} useful hours a segment, {n} segments, {wall / 24:.1f} days end to end")
