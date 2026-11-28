"""Servers of eight GPUs in lab.netsim, with ch. 21's published rates (each direction):
NVLink 450 GB/s per GPU through the server's NVLink switch, PCIe 5.0 x16 64 GB/s, one
400 Gb/s NIC per GPU, and one non-blocking switch joining every NIC. No latencies."""
from lab.netsim import Network, gbps

NVLINK, PCIE, NIC = 450e9, 64e9, gbps(400)


def cluster(servers, gpus=8):
    net = Network()
    net.switch("fabric")
    for s in range(servers):
        net.switch(f"nvs{s}")
        for g in range(gpus):
            net.link(net.host(f"s{s}g{g}"), f"nvs{s}", NVLINK)
        for g in range(gpus):
            net.switch(f"pcie{s}.{g}")
            net.switch(f"nic{s}.{g}")
            net.link(f"s{s}g{g}", f"pcie{s}.{g}", PCIE)
            net.link(f"pcie{s}.{g}", f"nic{s}.{g}", PCIE)
            net.link(f"nic{s}.{g}", "fabric", NIC)
    return net
