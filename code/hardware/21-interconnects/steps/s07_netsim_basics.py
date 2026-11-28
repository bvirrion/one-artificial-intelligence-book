"""lab.netsim's simplest case: two hosts and one link. A transfer's time is the sender's
overhead plus the link's latency plus the bytes over the bandwidth, alpha + n beta, to the
last digit."""
from lab.netsim import Flow, Network, gbps, simulate

net = Network()
net.host("a", overhead=5e-6)                       # software time to start a send
net.host("b")
net.link("a", "b", gbps(100), latency=2e-6)        # 12.5 GB/s each way, 2 us
alpha, beta = 7e-6, 1 / gbps(100)
print(f"{'bytes':>13s} {'netsim s':>12s} {'alpha + n beta s':>17s}  equal")
for n in (1, 10**3, 10**6, 10**9):
    t = simulate(net, [Flow("a", "b", n)]).time
    print(f"{n:13,d} {t:12.9f} {alpha + n * beta:17.9f}  {abs(t - (alpha + n * beta)) < 1e-15}")
print(f"path {net.route('a', 'b')}, alpha {net.alpha(['a', 'b']):.6f} s")
