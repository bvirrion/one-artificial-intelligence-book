"""A k = 4 fat tree, every link 100 GB/s, and a permutation: host i sends 1 GB to host
(i + 8) mod 16, in another pod. With netsim's single fewest-hop route, with Al-Fares's
two-level rule (the uplink at each level chosen by the destination's number, staggered by
the switch's own), and with each flow spread over every equal path."""
from lab.netsim import GB, Flow, simulate
from topo import fat_tree, spread

K = 4
net = fat_tree(K, 100e9)
pairs = [(f"h{i}", f"h{(i + 8) % 16}") for i in range(16)]


def two_level(src, dst, k=K):
    """The path of the paper's suffix rule, for hosts in different pods."""
    half, s, d = k // 2, int(src[1:]), int(dst[1:])
    pod, edge = divmod(s // half, half)
    dpod, dedge = divmod(d // half, half)
    assert pod != dpod, "inter-pod pairs only"
    host = d % half                                # the destination's number on its edge switch
    agg = (host + edge) % half
    core = agg * half + (host + agg) % half
    return (src, f"edge{pod}.{edge}", f"agg{pod}.{agg}", f"core{core}",
            f"agg{dpod}.{agg}", f"edge{dpod}.{dedge}", dst)


if __name__ == "__main__":
    ideal = 1 * GB / 100e9
    cases = {"one route per pair": [Flow(a, b, GB) for a, b in pairs],
             "two-level rule": [Flow(a, b, GB, path=two_level(a, b)) for a, b in pairs],
             "spread over all": [f for i, (a, b) in enumerate(pairs)
                                 for f in spread(net, a, b, GB, i)]}
    for name, flows in cases.items():
        r = simulate(net, flows)
        busiest = max(r.link_bytes.values())
        print(f"{name:19s} {1e3 * r.time:6.1f} ms, {ideal / r.time:4.0%} of full rate; "
              f"busiest link carries {busiest / GB:.0f} GB")
