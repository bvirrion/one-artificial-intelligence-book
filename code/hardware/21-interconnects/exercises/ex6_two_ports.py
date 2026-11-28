"""s09's two shards again, with the receiver's bottleneck removed in two ways: a second
receiving server, and a second port on the same receiver through a second leaf switch."""
import common  # noqa: F401
from lab.netsim import GB, Flow, Network, gbps, simulate


def network(receivers, leaves):
    net = Network()
    net.host("a")
    for name in receivers:
        net.host(name)
    for i in range(2):
        net.switch(f"nic{i}")
        net.link("a", f"nic{i}", gbps(1600))
    for i in range(leaves):
        net.switch(f"leaf{i}")
    for i in range(2):
        net.link(f"nic{i}", f"leaf{i % leaves}", gbps(400))
    for name in receivers:
        for i in range(leaves):
            net.link(f"leaf{i}", name, gbps(400))
    return net


cases = {"one receiver, one port (s09)": (network(["b"], 1), ["b", "b"]),
         "two receivers": (network(["b", "c"], 1), ["b", "c"]),
         "one receiver, two ports": (network(["b"], 2), ["b", "b"])}
for label, (net, dsts) in cases.items():
    flows = [Flow("a", d, 10 * GB, path=next(p for p in net.shortest_paths("a", d) if p[1] == f"nic{i}"))
             for i, d in enumerate(dsts)]
    print(f"{label:30s} {simulate(net, flows).time:.2f} s")
