"""Messages, rounds and bytes of each all-reduce, counted from the algorithms, for one message of n bytes per rank."""
import math


def counts(algo, world, n):
    """(messages in total, rounds, bytes that the busiest rank sends)."""
    log = int(math.log2(world))
    if algo == "star":
        return 2 * (world - 1), 2 * (world - 1), (world - 1) * n
    if algo == "doubling":  # world a power of two
        return world * log, log, log * n
    if algo == "ring":
        return 2 * world * (world - 1), 2 * (world - 1), 2 * (world - 1) * n // world
    raise ValueError(algo)


N = 1_000_000
print(f"all-reduce of {N:,} bytes per rank: rounds, and megabytes the busiest rank sends")
print("    P" + "".join(f"{algo:>18}" for algo in ("star", "doubling", "ring")))
for world in (2, 4, 8, 16, 64, 256, 1024):
    cells = [counts(algo, world, N) for algo in ("star", "doubling", "ring")]
    print(f"{world:>5}" + "".join(f"{r:>8} {b / 1e6:9.3f}" for _, r, b in cells))
print("messages at P = 4:", {algo: counts(algo, 4, N)[0] for algo in ("star", "doubling", "ring")})
