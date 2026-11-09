"""Exercise 1: a model of chapter 14's star all-reduce. Rank r computes for c[r]; rank 0 waits for every rank, adds,
and sends back; each rank's wait is the time from the end of its own compute to the mean's arrival."""
COMM = 1.0  # ms: the sum and the sends, the same for everyone in this model


def waits(compute):
    done = max(compute) + COMM
    return [round(done - c, 2) for c in compute]


for compute in ([5.5, 5.5, 5.5, 5.5], [5.5, 5.5, 7.2, 5.5], [5.5, 6.4, 7.2, 5.5]):
    w = waits(compute)
    print(f"compute {compute}  wait {w}  waits least: rank {w.index(min(w))}  step {max(compute) + COMM:.1f} ms")
