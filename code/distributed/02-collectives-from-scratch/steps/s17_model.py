"""The cost model with a and b fitted in s16, rounded, carried to large worlds. A model, not a measurement."""
import math

A, B = 250e-6, 1 / 80e6  # seconds per round, seconds per byte


def cost(algo, world, n):
    log = math.log2(world)
    if algo == "star":
        return 2 * (world - 1) * (A + n * B)
    if algo == "doubling":
        return log * (A + n * B)
    return 2 * (world - 1) * A + 2 * (world - 1) / world * n * B  # ring


def crossover(world):
    """The message size above which the ring beats recursive doubling."""
    log = math.log2(world)
    return A * (2 * (world - 1) - log) / (B * (log - 2 * (world - 1) / world))


print("    P  ring beats doubling above   ms for 1 MB: star  doubling      ring")
for world in (4, 8, 16, 64, 256, 1024):
    star, dbl, ring = (1000 * cost(algo, world, 1e6) for algo in ("star", "doubling", "ring"))
    print(f"{world:>5}  {crossover(world) / 1e3:>17,.0f} kB {star:>17.1f} {dbl:>9.1f} {ring:>9.1f}")
