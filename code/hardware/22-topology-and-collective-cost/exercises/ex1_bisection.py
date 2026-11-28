"""Bisection bandwidth per host as networks grow from 16 to 64 hosts, every link 100 GB/s:
a ring, a square torus, and a fat tree (k = 4 at 16 hosts; 8 racks of 8 on 8 spines at 64)."""
import common  # noqa: F401
from topo import bisection, fat_tree, leaf_spine, ring, torus

B = 100e9
rows = {16: {"ring": ring(16, B), "torus": torus((4, 4), B), "fat tree": fat_tree(4, B)},
        64: {"ring": ring(64, B), "torus": torus((8, 8), B), "fat tree": leaf_spine(8, 8, 8, B)}}
for n, nets in rows.items():
    print(f"{n} hosts: " + ", ".join(f"{name} {bisection(net) / 1e9:.0f} GB/s "
                                     f"({bisection(net) / (n / 2) / 1e9:.1f} per host of a half)"
                                     for name, net in nets.items()))
