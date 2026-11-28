"""Four topologies of 16 hosts in lab.netsim, every link 100 GB/s: a star, a ring, a 4 x 4
torus and a k = 4 fat tree; their diameters and their bisection bandwidths."""
from topo import bisection, diameter, fat_tree, ring, star, torus

B = 100e9
nets = {"star": star(16, B), "ring": ring(16, B), "4 x 4 torus": torus((4, 4), B),
        "fat tree k=4": fat_tree(4, B)}
print(f"{'topology':>13s} {'switches':>8s} {'links':>6s} {'diameter':>8s} "
      f"{'bisection GB/s':>15s}")
for name, net in nets.items():
    switches = sum(kind == "switch" for kind in net.kinds.values())
    print(f"{name:>13s} {switches:8d} {len(net.links) // 2:6d} {diameter(net):8d} "
          f"{bisection(net) / 1e9:15.0f}")
