"""An RDMA write between two servers, as netsim models it: the memory registered on both
sides beforehand, and a NIC that moves the bytes with no CPU on the receiving side. Its
alpha and beta from published figures: a 400 Gb/s InfiniBand port, and an adapter latency
under 0.6 microseconds, as a secondary source gives it for the generation before."""
from lab.netsim import Flow, Network, gbps, simulate

RATE, ADAPTER = gbps(400), 0.6e-6                  # bytes per second; seconds
net = Network()
net.host("a", overhead=ADAPTER)
net.host("b")
net.link("a", "b", RATE)
print(f"alpha {1e6 * ADAPTER:.1f} us, beta {1e12 / RATE:.0f} ps per byte "
      f"({RATE / 1e9:.0f} GB/s); half the time is alpha at {ADAPTER * RATE / 1e3:.0f} kB")
print(f"{'bytes':>10s} {'us':>9s} {'GB/s achieved':>14s}")
for n in (8, 512, 4096, 65536, 2**20, 8 * 2**20):
    t = simulate(net, [Flow("a", "b", n)]).time
    print(f"{n:10,d} {1e6 * t:9.2f} {n / t / 1e9:14.2f}")
