"""A 1 GB all-reduce over 8 servers of 8 GPUs (cluster.py): a flat ring of all 64 in server
order; a hierarchy through one leader per server (reduce inside over NVLink, ring across the
8 leaders, broadcast back); and a hierarchy through every GPU (reduce-scatter inside, 8 rings
across servers at once, one per local rank, each on its own NIC, all-gather inside)."""
from algos import ring, ring_step
from cluster import cluster
from lab.netsim import GB, Flow, run_phases

S, G, N = 8, 8, 1 * GB
net = cluster(S)
gpus = [[f"s{s}g{g}" for g in range(G)] for s in range(S)]
flat, _ = ring(net, [x for server in gpus for x in server], N)


def inside_tree(n):
    """Binomial reduce to g0 inside every server at once: 3 phases of whole messages."""
    return [[Flow(row[g], row[g - 2**k], n)
             for row in gpus for g in range(G) if g % 2**(k + 1) == 2**k]
            for k in range(3)]


up, _ = run_phases(net, inside_tree(N))
across, _ = ring(net, [row[0] for row in gpus], N)
leaders = 2 * up + across                          # the broadcast back mirrors the reduce

step_in = [f for row in gpus for f in ring_step(row, N / G)]
inside, _ = run_phases(net, [step_in])
step_across = [f for g in range(G) for f in ring_step([row[g] for row in gpus], N / G / S)]
cross, _ = run_phases(net, [step_across])
every = 2 * (G - 1) * inside + 2 * (S - 1) * cross
print(f"flat ring of 64:          {1e3 * flat:6.2f} ms")
print(f"hierarchy via leaders:    {1e3 * leaders:6.2f} ms  ({1e3 * 2 * up:.2f} inside, "
      f"{1e3 * across:.2f} across)")
print(f"hierarchy via every GPU:  {1e3 * every:6.2f} ms  "
      f"({1e3 * 2 * (G - 1) * inside:.2f} inside, "
      f"{1e3 * 2 * (S - 1) * cross:.2f} across)")
