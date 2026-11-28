"""The weekend problem: the all-reduce of a 7-billion-parameter model's gradients in bfloat16,
14 GB, on 32 servers of 8 GPUs with cluster.py's published rates and an assumed 5 us of
software per message. A flat ring of all 256 GPUs in server order, a binomial tree, and the
hierarchy through every GPU; the best; and the sizes at which the winner changes."""
import common  # noqa: F401
from algos import ring, ring_step, tree
from cluster import cluster
from lab.netsim import run_phases

S, G, ALPHA, N = 32, 8, 5e-6, 14e9
net = cluster(S)
for host in net.overhead:
    net.overhead[host] = ALPHA
gpus = [[f"s{s}g{g}" for g in range(G)] for s in range(S)]
order = [x for row in gpus for x in row]


def hierarchy(n):
    inside, _ = run_phases(net, [[f for row in gpus for f in ring_step(row, n / G)]])
    across, _ = run_phases(net, [[f for g in range(G)
                                  for f in ring_step([row[g] for row in gpus], n / G / S)]])
    return 2 * (G - 1) * inside + 2 * (S - 1) * across


ALGOS = {"flat ring": lambda n: ring(net, order, n)[0], "tree": lambda n: tree(net, order, n),
         "hierarchy": hierarchy}


def crossover(a, b, low=1e3, high=1e11):
    """The size at which algorithm b stops beating a (a is slower below, faster above)."""
    while high / low > 1.001:
        mid = (low * high) ** 0.5
        low, high = (mid, high) if ALGOS[a](mid) > ALGOS[b](mid) else (low, mid)
    return low


if __name__ == "__main__":
    times = {name: f(N) for name, f in ALGOS.items()}
    for name, t in times.items():
        print(f"{name:10s} {1e3 * t:9.2f} ms")
    print(f"best: {min(times, key=times.get)}")
    for n in (4096, 2**20):
        print(f"{n:9,d} bytes: " + ", ".join(f"{k} {1e6 * f(n):.0f} us" for k, f in ALGOS.items()))
    print(f"the hierarchy beats the tree from {crossover('hierarchy', 'tree') / 1e3:,.0f} kB; "
          f"the flat ring beats the tree from {crossover('flat ring', 'tree') / 1e6:,.1f} MB")
