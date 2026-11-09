"""Exercises 3 and 8 and the weekend problem, from the latency-bandwidth model. A model, not a measurement."""
import math

LAPTOP = (250e-6, 1 / 80e6)  # alpha in seconds, beta in seconds per byte
LINK = (10e-6, 1 / 25e9)  # the problem's second link


def cost(algo, world, n, alpha, beta):
    log = math.log2(world)
    if algo == "star":
        return 2 * (world - 1) * (alpha + n * beta)
    if algo == "doubling":
        return log * (alpha + n * beta)
    if algo == "halving":  # exercise 8: reduce-scatter by recursive halving, all-gather by recursive doubling
        return 2 * log * alpha + 2 * (world - 1) / world * n * beta
    return 2 * (world - 1) * alpha + 2 * (world - 1) / world * n * beta  # the ring


def crossover(world, alpha, beta):
    log = math.log2(world)
    return alpha * (2 * (world - 1) - log) / (beta * (log - 2 * (world - 1) / world))


def row(label, world, n, link, algos=("star", "doubling", "ring")):
    print(f"{label}: " + ", ".join(f"{a} {1000 * cost(a, world, n, *link):.4g} ms" for a in algos))


row("exercise 3, P = 8, 4 kB", 8, 4_000, LAPTOP)
row("exercise 3, P = 8, 64 MB", 8, 64e6, LAPTOP)
row("exercise 8, P = 1024, 1 MB", 1024, 1e6, LAPTOP, ("doubling", "ring", "halving"))
print(f"problem 6: n* at P = 4 = {crossover(4, *LAPTOP) / 1e3:.0f} kB")
print(f"problem 7: n* grows from P = 64 to 1024 by {crossover(1024, *LAPTOP) / crossover(64, *LAPTOP):.2f}, "
      f"approximation by {(2048 / 10) / (128 / 6):.2f}")
print(f"problem 8: alpha/beta = {LAPTOP[0] / LAPTOP[1]:,.0f} bytes on the laptop, {LINK[0] / LINK[1]:,.0f} on the link")
for world in (64, 1024):
    print(f"problem 9 and 14: n* at P = {world} on the link = {crossover(world, *LINK) / 1e6:.2f} MB")
row("problem 14, P = 64, 400 MB", 64, 400e6, LINK)
row("problem 14, P = 1024, 400 MB", 1024, 400e6, LINK)
row("problem 15, P = 1024, 8 bytes", 1024, 8, LINK)
one = cost("ring", 1024, 400e6, *LINK)
bucket = min(cost(a, 1024, 4e6, *LINK) for a in ("doubling", "ring", "halving"))
best = min(("doubling", "ring"), key=lambda a: cost(a, 1024, 4e6, *LINK))
print(f"problem 16: one ring of 400 MB {1000 * one:.4g} ms; 100 buckets of 4 MB by {best} "
      f"{1000 * cost(best, 1024, 4e6, *LINK):.4g} ms each, {100 * 1000 * cost(best, 1024, 4e6, *LINK):.4g} ms in all; "
      f"by halving {100 * 1000 * bucket:.4g} ms")
print(f"problem 17: bound 2 (P - 1) / P n beta at P = 1024 = {1000 * 2 * 1023 / 1024 * 400e6 / 25e9:.4g} ms")
