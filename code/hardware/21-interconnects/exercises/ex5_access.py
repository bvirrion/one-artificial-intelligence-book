"""Three flows into one 400 Gb/s link; one of them arrives through a 100 Gb/s access link.
Equal thirds against the max-min fair shares."""
import common  # noqa: F401
from lab.netsim import GB, Flow, Network, gbps, simulate

net = Network()
net.switch("s")
net.host("r")
net.link("s", "r", gbps(400))
for name, rate in (("slow", 100), ("x", 400), ("y", 400)):
    net.host(name)
    net.link(name, "s", gbps(rate))
r = simulate(net, [Flow(n, "r", GB, name=n) for n in ("slow", "x", "y")])
print("equal thirds: " + ", ".join(f"{n} {400 / 3:.0f} Gb/s" for n in ("slow", "x", "y"))
      + f"; {400 / 3 - 100:.0f} Gb/s of slow's third unused")
print("max-min:      " + ", ".join(f"{n} {8 * v / 1e9:.0f} Gb/s" for n, v in r.rates[0][1].items()))
print("finish: " + ", ".join(f"{n} {1e3 * t:.2f} ms" for n, t in r.finish.items()))
