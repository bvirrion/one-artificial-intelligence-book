"""A server with two 400 Gb/s NICs sends two shards of 10 GB to another server, one shard
through each NIC. A planner adds the NICs' bandwidths; netsim follows the bytes to the
receiver's single 400 Gb/s port, which both flows cross."""
from lab.netsim import GB, Flow, Network, gbps, simulate

net = Network()
for name in ("a", "b"):
    net.host(name)
for name in ("nic0", "nic1", "leaf"):
    net.switch(name)
net.link("a", "nic0", gbps(1600))                  # inside the server: not the limit
net.link("a", "nic1", gbps(1600))
net.link("nic0", "leaf", gbps(400))
net.link("nic1", "leaf", gbps(400))
net.link("leaf", "b", gbps(400))                   # the receiver has one port
flows = [Flow("a", "b", 10 * GB, path=("a", f"nic{i}", "leaf", "b")) for i in range(2)]
planned = 20 * GB / (2 * gbps(400))
r = simulate(net, flows)
print(f"planned, NIC bandwidths added: {planned:.2f} s")
hops = [set(zip(p, p[1:], strict=False)) for p in r.paths.values()]
shared = [net.links[key] for key in hops[0] & hops[1]]
print(f"netsim: {r.time:.2f} s; both flows cross " + ", ".join(
    f"{k.src} -> {k.dst} ({8 * k.bandwidth / 1e9:.0f} Gb/s)" for k in shared))
print(f"the plan is {r.time / planned:.1f} times too fast")
