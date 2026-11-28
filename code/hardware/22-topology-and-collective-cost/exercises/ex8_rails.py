"""8 servers of 8 GPUs with cluster.py's rates, but rail-optimised: NIC g of every server on
rail switch g, and the 8 rail switches joined by one spine at 100 GB/s each, 4:1. A 1 GB
all-reduce as a flat ring in server order and as s09's hierarchy through every GPU, on this
network and on cluster.py's non-blocking one."""
import common  # noqa: F401
from algos import ring, ring_step
from cluster import NIC, NVLINK, PCIE, cluster
from lab.netsim import Network, run_phases

S, G, N = 8, 8, 1e9


def rails():
    net = Network()
    net.switch("spine")
    for g in range(G):
        net.switch(f"rail{g}")
        net.link(f"rail{g}", "spine", 100e9)
    for s in range(S):
        net.switch(f"nvs{s}")
        for g in range(G):
            net.link(net.host(f"s{s}g{g}"), f"nvs{s}", NVLINK)
        for g in range(G):
            net.switch(f"pcie{s}.{g}")
            net.switch(f"nic{s}.{g}")
            net.link(f"s{s}g{g}", f"pcie{s}.{g}", PCIE)
            net.link(f"pcie{s}.{g}", f"nic{s}.{g}", PCIE)
            net.link(f"nic{s}.{g}", f"rail{g}", NIC)
    return net


def hierarchy(net, gpus):
    inside, _ = run_phases(net, [[f for row in gpus for f in ring_step(row, N / G)]])
    across, _ = run_phases(net, [[f for g in range(G)
                                  for f in ring_step([row[g] for row in gpus], N / G / S)]])
    return 2 * (G - 1) * inside + 2 * (S - 1) * across


gpus = [[f"s{s}g{g}" for g in range(G)] for s in range(S)]
for name, net in (("non-blocking", cluster(S)), ("rails, 4:1 spine", rails())):
    flat, _ = ring(net, [x for row in gpus for x in row], N)
    print(f"{name:17s} flat ring {1e3 * flat:6.2f} ms, hierarchy {1e3 * hierarchy(net, gpus):5.2f} ms")
