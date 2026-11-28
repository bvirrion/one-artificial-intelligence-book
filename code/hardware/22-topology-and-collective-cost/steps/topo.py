"""Topologies in lab.netsim, all hosts h0, h1, ... and all links of one bandwidth B unless an
argument says otherwise, with the two numbers that describe a topology: its diameter in
links between hosts, and its bisection bandwidth found by sending across a cut."""
from itertools import combinations

from lab.netsim import Flow, Network, simulate


def star(n, bw):
    net = Network()
    net.switch("s")
    for i in range(n):
        net.link(net.host(f"h{i}"), "s", bw)
    return net


def _routers(net, n, bw):
    """A host behind each router; the host's link is not a limit."""
    for i in range(n):
        net.switch(f"r{i}")
        net.link(net.host(f"h{i}"), f"r{i}", 12 * bw)


def ring(n, bw):
    net = Network()
    _routers(net, n, bw)
    for i in range(n):
        net.link(f"r{i}", f"r{(i + 1) % n}", bw)
    return net


def torus(dims, bw):
    """A torus with wraparound in every dimension; host i sits at the coordinates of i."""
    net, size = Network(), 1
    for d in dims:
        size *= d
    _routers(net, size, bw)
    for i in range(size):
        stride = 1
        for d in dims:
            x = (i // stride) % d
            j = i + ((x + 1) % d - x) * stride
            if d > 2 or x == 0:                    # a dimension of 2 has one link, not two
                net.link(f"r{i}", f"r{j}", bw)
            stride *= d
    return net


def fat_tree(k, bw, uplink=None):
    """Al-Fares's k-ary fat tree: k pods of k/2 edge and k/2 aggregation switches, (k/2)^2
    cores, k^3/4 hosts. uplink: the bandwidth of every link above the edge (default bw)."""
    up, half, net = uplink or bw, k // 2, Network()
    for c in range(half * half):
        net.switch(f"core{c}")
    for p in range(k):
        for e in range(half):
            net.switch(f"edge{p}.{e}")
            net.switch(f"agg{p}.{e}")
        for e in range(half):
            for h in range(half):
                net.link(net.host(f"h{(p * half + e) * half + h}"), f"edge{p}.{e}", bw)
            for a in range(half):
                net.link(f"edge{p}.{e}", f"agg{p}.{a}", up)
        for a in range(half):
            for c in range(half):
                net.link(f"agg{p}.{a}", f"core{a * half + c}", up)
    return net


def hosts(net):
    return [n for n, kind in net.kinds.items() if kind == "host"]


def diameter(net):
    return max(len(net.route(a, b)) - 1 for a, b in combinations(hosts(net), 2))


def spread(net, src, dst, nbytes, name):
    """One flow per fewest-hop path, the bytes split evenly: a perfect multipath."""
    paths = net.shortest_paths(src, dst)
    return [Flow(src, dst, nbytes / len(paths), name=f"{name}/{j}", path=p)
            for j, p in enumerate(paths)]


def bisection(net):
    """Bytes per second across the cut between the first and the second half of the hosts:
    each host sends to its partner in the other half, both ways, spread over every fewest-hop
    path; the total rate, halved, is the cut's capacity in one direction."""
    hs = hosts(net)
    half = len(hs) // 2
    flows = []
    for i, (a, b) in enumerate(zip(hs[:half], hs[half:], strict=True)):
        flows += spread(net, a, b, 1.0, f"out{i}") + spread(net, b, a, 1.0, f"back{i}")
    return sum(simulate(net, flows).rates[0][1].values()) / 2


def leaf_spine(racks, per_rack, spines, bw):
    """A two-level fat tree: racks of hosts on a leaf switch each, every leaf linked once to
    every spine. Oversubscription per_rack : spines when all links have bandwidth bw."""
    net = Network()
    for s in range(spines):
        net.switch(f"spine{s}")
    for r in range(racks):
        net.switch(f"leaf{r}")
        for h in range(per_rack):
            net.link(net.host(f"h{r * per_rack + h}"), f"leaf{r}", bw)
        for s in range(spines):
            net.link(f"leaf{r}", f"spine{s}", bw)
    return net


def by_destination(net, src, dst):
    """Of the equal paths, the one the destination's number picks, as a static table does."""
    paths = net.shortest_paths(src, dst)
    return paths[int(dst[1:]) % len(paths)]
