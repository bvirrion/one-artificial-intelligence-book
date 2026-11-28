"""A job of 32 hosts on s06's 4:1 tree (8 racks of 8, 2 spines, 100 GB/s) runs a ring
all-reduce of 1 GB in rank order. Placed in 4 whole racks, then 4 hosts in each of the 8
racks in rack order, then the same 32 hosts with the ranks dealt round the racks."""
import common  # noqa: F401
from algos import ring
from topo import by_destination, leaf_spine

net = leaf_spine(8, 8, 2, 100e9)
placements = {"4 whole racks": [f"h{i}" for i in range(32)],
              "4 per rack, rack order": [f"h{8 * r + j}" for r in range(8) for j in range(4)],
              "4 per rack, dealt round": [f"h{8 * r + j}" for j in range(4) for r in range(8)]}
for name, order in placements.items():
    t, _ = ring(net, order, 1e9, lambda a, b: by_destination(net, a, b))
    print(f"{name:24s} {1e3 * t:6.2f} ms")
