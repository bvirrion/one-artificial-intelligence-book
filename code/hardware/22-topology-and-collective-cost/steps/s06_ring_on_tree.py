"""A ring all-reduce of 1 GB over 64 hosts in 8 racks of 8, every link 100 GB/s: on a
two-level fat tree with 8 spines (1:1) and with 2 spines (4:1), with the ring laid out in
rack order and in a random order. Each of the 2(P - 1) steps moves N/P bytes from every
host to the next at once; netsim times one step, and the steps are all alike."""
import random

from lab.netsim import GB, Flow, simulate
from topo import by_destination, leaf_spine, spread

P, N = 64, 1 * GB


def ring_time(net, order, multipath=False):
    pairs = list(zip(order, order[1:] + order[:1], strict=True))
    if multipath:                                  # every equal path, the bytes split evenly
        flows = [f for i, (a, b) in enumerate(pairs) for f in spread(net, a, b, N / P, i)]
    else:                                          # one static path per destination
        flows = [Flow(a, b, N / P, path=by_destination(net, a, b)) for a, b in pairs]
    step = simulate(net, flows)
    return 2 * (P - 1) * step.time


rack_order = [f"h{i}" for i in range(P)]
shuffled = rack_order[:]
random.Random(0).shuffle(shuffled)
if __name__ == "__main__":
    print(f"{'network':>14s} {'rack order ms':>14s} {'random ms':>10s} "
          f"{'random, multipath ms':>21s}")
    for label, spines in (("8 spines, 1:1", 8), ("2 spines, 4:1", 2)):
        net = leaf_spine(8, 8, spines, 100e9)
        times = [1e3 * ring_time(net, rack_order), 1e3 * ring_time(net, shuffled),
                 1e3 * ring_time(net, shuffled, multipath=True)]
        print(f"{label:>14s} {times[0]:14.2f} {times[1]:10.2f} {times[2]:21.2f}")
    print(f"the model with B = 100 GB/s: {1e3 * 2 * (P - 1) / P * N / 100e9:.2f} ms")
