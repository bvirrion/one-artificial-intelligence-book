"""One link, two flows in opposite directions: full duplex, as netsim builds links by
default, and the same link modelled as one channel that both directions share."""
import common  # noqa: F401
from lab.netsim import GB, Flow, Network, gbps, simulate

full = Network()
for h in ("a", "b"):
    full.host(h)
full.link("a", "b", gbps(400))
half = Network()
for h in ("a", "b"):
    half.host(h)
half.switch("in")
half.switch("out")
for h in ("a", "b"):                               # every byte, either way, crosses in -> out
    half.link(h, "in", gbps(1600), duplex=False)
    half.link("out", h, gbps(1600), duplex=False)
half.link("in", "out", gbps(400), duplex=False)
flows = [Flow("a", "b", GB), Flow("b", "a", GB)]
print(f"full duplex: {1e3 * simulate(full, flows).time:.2f} ms")
print(f"one channel: {1e3 * simulate(half, flows).time:.2f} ms")
