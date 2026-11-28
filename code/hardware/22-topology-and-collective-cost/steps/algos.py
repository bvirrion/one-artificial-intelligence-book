"""All-reduce algorithms as phases of flows for lab.netsim: in each phase every flow starts
together, and the next phase waits for the slowest. `order` lists the hosts in rank order;
`route(src, dst)` gives a flow's path (None: the network's own fewest-hop route)."""
from math import log2

from lab.netsim import Flow, run_phases


def _flow(src, dst, n, route):
    return Flow(src, dst, n, path=route(src, dst) if route else None)


def ring_step(order, n, route=None):
    """One step of a ring: every rank sends n bytes to the next."""
    p = len(order)
    return [_flow(order[i], order[(i + 1) % p], n, route) for i in range(p)]


def ring(net, order, n, route=None):
    """2(P - 1) identical steps of n/P bytes: one is simulated, the time multiplied."""
    p = len(order)
    seconds, (step,) = run_phases(net, [ring_step(order, n / p, route)])
    return 2 * (p - 1) * seconds, step


def tree(net, order, n, route=None):
    """A reduce up a binomial tree to order[0], then a broadcast back down: whole messages."""
    p = len(order)
    rounds = int(log2(p))
    assert 2**rounds == p, "P a power of two"
    up = [[_flow(order[r], order[r - 2**k], n, route)
           for r in range(p) if r % 2**(k + 1) == 2**k]
          for k in range(rounds)]
    down = [[_flow(f.dst, f.src, n, route) for f in phase] for phase in reversed(up)]
    seconds, _ = run_phases(net, up + down)
    return seconds
