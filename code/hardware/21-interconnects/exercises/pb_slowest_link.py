"""The weekend problem: a 10 GB shard between two GPUs, on servers.py's published rates.
I: across servers, the path, the time and the link that bounds it. II: inside one server.
III: the bounding link made faster than every other: the next limit. IV: all eight GPUs of
server A sending at once, with one NIC per GPU and with two NICs per server."""
import common  # noqa: F401
from lab.netsim import GB, Flow, Network, gbps, simulate
from servers import NIC, PCIE, describe, two_servers

SHARD = 10 * GB


def one(net, src, dst):
    r = simulate(net, [Flow(src, dst, SHARD)])
    return r.time, describe(net, r.paths["f0"])


def shared_nics(gpus=8, nics=2, nvlink=18 * 25e9):
    """servers.py's servers, but gpus / nics GPUs behind each PCIe switch and its NIC."""
    net = Network()
    net.switch("leaf")
    for s in "AB":
        net.switch(f"nvswitch{s}")
        for k in range(nics):
            net.switch(f"pcie{k}{s}")
            net.switch(f"nic{k}{s}")
            net.link(f"pcie{k}{s}", f"nic{k}{s}", PCIE)
            net.link(f"nic{k}{s}", "leaf", NIC)
        for g in range(gpus):
            net.host(f"gpu{g}{s}")
            net.link(f"gpu{g}{s}", f"nvswitch{s}", nvlink)
        for g in range(gpus):
            net.link(f"gpu{g}{s}", f"pcie{g * nics // gpus}{s}", PCIE)
    return net


print("Part I, across servers:")
cross, path = one(two_servers(), "gpu0A", "gpu0B")
print(f"  {1e3 * cross:.1f} ms: {path}")
print("Part II, inside server A:")
inside, path = one(two_servers(), "gpu0A", "gpu1A")
print(f"  {1e3 * inside:.1f} ms: {path}; {cross / inside:.0f} times faster")
print("Part III, the NIC made ten times faster than PCIe:")
fast, path = one(two_servers(nic=10 * PCIE), "gpu0A", "gpu0B")
print(f"  {1e3 * fast:.1f} ms: {path}; {cross / fast:.2f} times faster")
print("Part IV, eight shards at once, gpu{g}A to gpu{g}B:")
for label, net in (("one NIC per GPU", two_servers()), ("two NICs per server", shared_nics())):
    r = simulate(net, [Flow(f"gpu{g}A", f"gpu{g}B", SHARD) for g in range(8)])
    print(f"  {label:20s} {1e3 * r.time:6.1f} ms, {8 * SHARD / r.time / 1e9:4.0f} GB/s in all")
print(f"  (each NIC {gbps(400) / 1e9:.0f} GB/s; PCIe 5.0 x16 {PCIE / 1e9:.0f} GB/s each way)")
