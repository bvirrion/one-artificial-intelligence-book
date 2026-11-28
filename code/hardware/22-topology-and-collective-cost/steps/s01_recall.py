"""Book 8's latency-bandwidth model for three all-reduce algorithms, as functions: the ring,
recursive doubling, and a binomial tree that reduces to one rank and broadcasts back. One
table at P = 8 to 1,024 for a 4 kB and a 1 GB message, alpha 5 us, 50 GB/s."""
from math import ceil, log2


def ring(p, n, alpha, beta):
    """2(P - 1) steps of n/P bytes: bandwidth-optimal, latency linear in P."""
    return 2 * (p - 1) * (alpha + n / p * beta)


def doubling(p, n, alpha, beta):
    """log2 P exchanges of the whole message (P a power of two)."""
    return log2(p) * (alpha + n * beta)


def tree(p, n, alpha, beta):
    """A reduce up a binomial tree, then a broadcast down it: 2 ceil(log2 P) whole messages."""
    return 2 * ceil(log2(p)) * (alpha + n * beta)


ALGOS = {"ring": ring, "doubling": doubling, "tree": tree}

if __name__ == "__main__":
    alpha, beta = 5e-6, 1 / 50e9
    print(f"{'P':>5s} {'n':>6s} " + " ".join(f"{a + ' ms':>12s}" for a in ALGOS))
    for n, label in ((4096, "4 kB"), (10**9, "1 GB")):
        for p in (8, 64, 1024):
            print(f"{p:5d} {label:>6s} "
                  + " ".join(f"{1e3 * f(p, n, alpha, beta):12.3f}" for f in ALGOS.values()))
