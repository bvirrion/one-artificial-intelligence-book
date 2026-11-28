"""Four hosts on one switch, 400 Gb/s links, 1 GB per flow: each host sending to the next
(a ring), then every host sending to host 0 (incast), then every pair both ways at once."""
import common  # noqa: F401
from lab.netsim import GB, Flow, Network, gbps, simulate

net = Network()
net.switch("s")
for i in range(4):
    net.host(f"h{i}")
    net.link(f"h{i}", "s", gbps(400))
patterns = {"ring": [Flow(f"h{i}", f"h{(i + 1) % 4}", GB) for i in range(4)],
            "incast to h0": [Flow(f"h{i}", "h0", GB) for i in range(1, 4)],
            "all pairs": [Flow(f"h{i}", f"h{j}", GB) for i in range(4) for j in range(4) if i != j]}
for name, flows in patterns.items():
    r = simulate(net, flows)
    busiest = max(r.link_bytes.values())
    print(f"{name:12s} {len(flows):2d} flows, done in {1e3 * r.time:6.2f} ms; "
          f"busiest link carries {busiest / GB:.0f} GB")
