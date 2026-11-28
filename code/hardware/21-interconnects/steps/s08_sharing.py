"""Sharing: two flows on one link get half each. Then three switches in a line, joined by
links of 100 and 200 Gb/s, and three flows, one crossing both links: max-min fair shares."""
from lab.netsim import Flow, Network, gbps, simulate


def shares(result):
    return ", ".join(f"{n} {8 * v / 1e9:.0f} Gb/s" for n, v in result.rates[0][1].items())


net = Network()
for h in ("a", "b"):
    net.host(h)
net.link("a", "b", gbps(100))
r = simulate(net, [Flow("a", "b", 10**9, name="first"), Flow("a", "b", 10**9, name="second")])
print(f"two flows, one link: {shares(r)}; done at {r.time:.2f} s, as one 2 GB flow")
line = Network()
for name in ("s1", "s2", "s3"):
    line.switch(name)
for host, switch in (("a", "s1"), ("b", "s2"), ("c", "s3")):
    line.host(host)
    line.link(host, switch, gbps(400))
line.link("s1", "s2", gbps(100))                  # link 1
line.link("s2", "s3", gbps(200))                  # link 2
flows = [Flow("a", "b", 10**9, name="a->b"), Flow("a", "c", 10**9, name="a->c"),
         Flow("b", "c", 10**9, name="b->c")]
r = simulate(line, flows)
print(f"three flows, two links: {shares(r)}")
print("finish: " + ", ".join(f"{n} {t:.3f} s" for n, t in r.finish.items()))
for n, rates in r.rates[1:]:
    print(f"at {n:.3f} s: "
          + ", ".join(f"{k} {8 * v / 1e9:.0f} Gb/s" for k, v in rates.items()))
