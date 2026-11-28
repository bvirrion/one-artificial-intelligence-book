"""100 random permutations on a k = 4 fat tree, 100 GB/s: the aggregate rate as a share of
the ideal, with one route per pair, a hash of the pair's names over the equal paths (as ECMP
does), Al-Fares's two-level rule, and every equal path at once."""
import random
import zlib

import common  # noqa: F401
from lab.netsim import Flow, simulate
from s04_fat_tree import two_level
from topo import fat_tree, spread

net = fat_tree(4, 100e9)


def hashed(a, b):
    paths = net.shortest_paths(a, b)
    return paths[zlib.crc32(f"{a}>{b}".encode()) % len(paths)]


def rule(a, b):
    return two_level(a, b) if int(a[1:]) // 4 != int(b[1:]) // 4 else None


rng, shares = random.Random(0), {"one route": [], "hash": [], "two-level rule": [], "all paths": []}
for _ in range(100):
    dst = list(range(16))
    while any(i == d for i, d in enumerate(dst)):  # nobody sends to itself
        rng.shuffle(dst)
    pairs = [(f"h{i}", f"h{d}") for i, d in enumerate(dst)]
    cases = {"one route": [Flow(a, b, 1.0) for a, b in pairs],
             "hash": [Flow(a, b, 1.0, path=hashed(a, b)) for a, b in pairs],
             "two-level rule": [Flow(a, b, 1.0, path=rule(a, b)) for a, b in pairs],
             "all paths": [f for i, (a, b) in enumerate(pairs) for f in spread(net, a, b, 1.0, i)]}
    for name, flows in cases.items():
        r = simulate(net, flows)
        shares[name].append(sum(r.rates[0][1].values()) / (16 * 100e9))
for name, s in shares.items():
    print(f"{name:15s} mean {sum(s) / len(s):5.1%} of the ideal, worst {min(s):5.1%}")
