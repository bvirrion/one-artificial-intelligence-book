"""A data loader's latency-bound reads on two published two-socket servers, with a share of its
memory on the other socket: the mean latency of a read and how much slower than all-local.
Published: Velten et al. 2022 (ICPE), idle DRAM latency in ns. Counted."""
SERVERS = {"2 x Xeon Gold 6248": (80, 138),                   # local, slowest remote
           "2 x EPYC 7702": (110, 218)}
for name, (local, remote) in SERVERS.items():
    print(name)
    for share in (0.0, 0.5, 1.0):
        mean = (1 - share) * local + share * remote
        print(f"  {share:4.0%} remote: {mean:5.1f} ns, {mean / local:.2f} times all-local")
