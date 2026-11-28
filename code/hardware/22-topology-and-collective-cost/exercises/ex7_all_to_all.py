"""An all-to-all of 64 MB per host, as a mixture of experts' layers exchange tokens, and a
ring all-reduce of 1 GB in index order, on 64 hosts with 600 GB/s each way per host: a
4 x 4 x 4 torus (six links of 100 GB/s per chip) and a two-level fat tree of 8 racks on 8
spines (one 600 GB/s link per host, 1:1). Each flow is spread over every equal path."""
import common  # noqa: F401
from algos import ring
from lab.netsim import simulate
from topo import bisection, leaf_spine, spread, torus

N = 64e6
nets = {"4 x 4 x 4 torus": torus((4, 4, 4), 100e9), "fat tree 1:1": leaf_spine(8, 8, 8, 600e9)}
hosts = [f"h{i}" for i in range(64)]
for name, net in nets.items():
    flows = [f for a in hosts for b in hosts if a != b for f in spread(net, a, b, N / 63, f"{a}>{b}")]
    a2a = simulate(net, flows).time
    allreduce, _ = ring(net, hosts, 1e9)
    print(f"{name:16s} bisection {bisection(net) / 1e12:4.1f} TB/s, all-to-all {1e3 * a2a:5.2f} ms, "
          f"ring all-reduce {1e3 * allreduce:6.2f} ms")
