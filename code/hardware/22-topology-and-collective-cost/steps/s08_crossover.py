"""On s07's single switch (64 hosts, alpha 5 us, 100 GB/s): the ring and the tree at 4 KiB,
the time a library that always uses the ring pays, and the size from which the ring wins,
found by bisection on netsim's times and from the model's formula."""
from algos import ring, tree
from s07_model_vs_sim import ALPHA, B, P, networks

net, order, _ = networks()["one switch"]


def gap(n):
    return ring(net, order, n)[0] - tree(net, order, n)


r, t = ring(net, order, 4096)[0], tree(net, order, 4096)
print(f"4,096 bytes: ring {1e6 * r:.0f} us, tree {1e6 * t:.0f} us; "
      f"the ring is {r / t:.1f} times slower")
low, high = 4096.0, 2.0**30
while high / low > 1.0001:                         # the gap changes sign once
    mid = (low * high) ** 0.5
    low, high = (mid, high) if gap(mid) > 0 else (low, mid)
k = 6                                              # log2 P
formula = ALPHA * (2 * (P - 1) - 2 * k) / ((2 * k - 2 * (P - 1) / P) / B)
print(f"the ring wins from {low / 1e6:.2f} MB in netsim, {formula / 1e6:.2f} MB by the formula")
