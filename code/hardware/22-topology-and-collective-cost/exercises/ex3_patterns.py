"""Three patterns on s06's 4:1 tree (8 racks of 8 hosts, 2 spines, 100 GB/s), 64 MB per
host: each host to a neighbour in its rack, a ring in rack order, and an all-to-all."""
import common  # noqa: F401
from lab.netsim import Flow, simulate
from topo import by_destination, leaf_spine

net = leaf_spine(8, 8, 2, 100e9)
N = 64e6
hosts = [f"h{i}" for i in range(64)]
patterns = {"inside racks": [Flow(h, f"h{i ^ 1}", N) for i, h in enumerate(hosts)],
            "ring, rack order": [Flow(h, hosts[(i + 1) % 64], N) for i, h in enumerate(hosts)],
            "all-to-all": [Flow(a, b, N / 63) for a in hosts for b in hosts if a != b]}
for name, flows in patterns.items():
    flows = [Flow(f.src, f.dst, f.nbytes, path=by_destination(net, f.src, f.dst)) for f in flows]
    r = simulate(net, flows)
    print(f"{name:17s} {1e3 * r.time:7.2f} ms; at full host rate {1e3 * N / 100e9:.2f} ms")
