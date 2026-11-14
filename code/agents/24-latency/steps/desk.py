"""A stand-in support desk for one turn of an agent: five read tools whose latencies are
drawn, seeded, from a lognormal around each one's median, and the calls whose results each
one needs. The latencies are ASSUMED, in seconds; nothing here calls a network."""
import math

MEDIAN = {"account": 0.30, "orders": 0.45, "shipment": 0.40, "help": 0.60, "policy": 0.25}
NEEDS = {"account": (), "orders": ("account",), "shipment": ("orders",), "help": (),
         "policy": ("account",)}
SPREAD = 0.4  # sigma of the log: one call in a hundred takes 2.5 times its median


def draw(rng, spread=SPREAD):
    """One turn's latencies, by tool."""
    return {n: m * math.exp(spread * rng.gauss(0, 1)) for n, m in MEDIAN.items()}


def sequential(lat):
    """Each call starts when the one before it ends: {tool: (start, end)}."""
    t, out = 0.0, {}
    for n in MEDIAN:
        out[n] = (t, t + lat[n])
        t += lat[n]
    return out


def parallel(lat):
    """Each call starts as soon as the calls it needs have ended."""
    out = {}
    for n in MEDIAN:  # MEDIAN lists every tool after the tools it needs
        start = max((out[d][1] for d in NEEDS[n]), default=0.0)
        out[n] = (start, start + lat[n])
    return out


def critical_path(lat):
    """The chain of calls that ends last under parallel(): its tools, first to last."""
    times = parallel(lat)
    n = max(times, key=lambda t: times[t][1])
    path = [n]
    while NEEDS[path[-1]]:
        path.append(max(NEEDS[path[-1]], key=lambda d: times[d][1]))
    return path[::-1]
