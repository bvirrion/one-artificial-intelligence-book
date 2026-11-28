"""s01's ring and tree costs against lab.netsim, 64 hosts, alpha 5 us (the sender's
overhead in netsim), 100 GB/s links, at three sizes: on one non-blocking switch, and on
s06's 4:1 tree with the ring laid out at random."""
from algos import ring, tree
from lab.netsim import Network
from s01_recall import ring as ring_model
from s01_recall import tree as tree_model
from s06_ring_on_tree import shuffled
from topo import by_destination, leaf_spine

P, ALPHA, B = 64, 5e-6, 100e9


def networks():
    flat = Network()
    flat.switch("s")
    for i in range(P):
        flat.link(flat.host(f"h{i}", overhead=ALPHA), "s", B)
    tight = leaf_spine(8, 8, 2, B)
    for name in tight.overhead:
        tight.overhead[name] = ALPHA
    return {"one switch": (flat, [f"h{i}" for i in range(P)], None),
            "4:1, random": (tight, shuffled, lambda a, b: by_destination(tight, a, b))}


if __name__ == "__main__":
    print(f"{'network':>12s} {'bytes':>11s} {'ring model':>11s} {'netsim':>9s} "
          f"{'tree model':>11s} {'netsim':>9s}   (ms)")
    for label, (net, order, route) in networks().items():
        for n in (4096, 2**20, 2**28):
            r, _ = ring(net, order, n, route)
            t = tree(net, order, n, route)
            print(f"{label:>12s} {n:11,d} "
                  f"{1e3 * ring_model(P, n, ALPHA, 1 / B):11.3f} {1e3 * r:9.3f} "
                  f"{1e3 * tree_model(P, n, ALPHA, 1 / B):11.3f} {1e3 * t:9.3f}")
