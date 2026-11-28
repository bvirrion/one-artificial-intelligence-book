"""Two servers of eight GPUs, with published link rates (each direction): NVLink 4 through
an NVLink switch, 450 GB/s per GPU (18 links of 25 GB/s); PCIe 5.0 x16, 64 GB/s; one
400 Gb/s NIC per GPU; one leaf switch between the servers. Latencies are left out."""
from lab.netsim import Network, gbps

NVLINK, PCIE, NIC = 18 * 25e9, 64e9, gbps(400)


def two_servers(gpus=8, nvlink=NVLINK, pcie=PCIE, nic=NIC):
    net = Network()
    net.switch("leaf")
    for s in "AB":
        net.switch(f"nvswitch{s}")
        for g in range(gpus):
            net.host(f"gpu{g}{s}")
            net.link(f"gpu{g}{s}", f"nvswitch{s}", nvlink)
        for g in range(gpus):                      # after NVLink, so same-server routes use it
            net.switch(f"pcie{g}{s}")
            net.switch(f"nic{g}{s}")
            net.link(f"gpu{g}{s}", f"pcie{g}{s}", pcie)
            net.link(f"pcie{g}{s}", f"nic{g}{s}", pcie)
            net.link(f"nic{g}{s}", "leaf", nic)
    return net


def describe(net, path):
    neck = net.bottleneck(path)
    return (f"{' -> '.join(path)}; slowest {neck.src} -> {neck.dst}, "
            f"{neck.bandwidth / 1e9:.0f} GB/s")
