"""s04's permutation on the same fat tree with every link above the edge at 25 GB/s: each
edge switch has 200 GB/s of hosts below it and 50 above, an oversubscription of 4:1. Then a
permutation that stays under each edge switch."""
from lab.netsim import GB, Flow, simulate
from s04_fat_tree import pairs, two_level
from topo import bisection, fat_tree

net = fat_tree(4, 100e9, uplink=25e9)
print(f"bisection {bisection(net) / 1e9:.0f} GB/s, against 800 for s04's tree")
r = simulate(net, [Flow(a, b, GB, path=two_level(a, b)) for a, b in pairs])
slowest = min(r.rates[0][1].values())
print(f"across pods: {1e3 * r.time:.1f} ms, slowest flow {slowest / 1e9:.0f} GB/s")
local = [Flow(f"h{i}", f"h{i ^ 1}", GB) for i in range(16)]     # h0 <-> h1, h2 <-> h3, ...
r = simulate(net, local)
print(f"under each edge switch: {1e3 * r.time:.1f} ms, slowest flow "
      f"{min(r.rates[0][1].values()) / 1e9:.0f} GB/s")
