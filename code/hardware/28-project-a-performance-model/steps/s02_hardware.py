"""The published specifications as records, the roofline of each part with lab.roofline, the
smallest matrix product of any point on that roofline, and the ring all-reduce of
lab.perfmodel checked against a flow simulation in lab.netsim."""
from lab.netsim import Network, gbps
from lab.perfmodel import netsim_ring, ring_all_reduce
from lab.roofline import Roof
from points import POINTS
from throughput import ALPHA_NET, NETWORK, NVLINK, PARTS

for name, hw in PARTS.items():
    roof = Roof(hw.peak_flops, hw.bandwidth, name)
    print(f"{roof}\n  NVLink {NVLINK[name] / 1e9:.0f} GB/s, NIC {NETWORK[name] / 1e9:.0f} GB/s")
    rows = [x for x in POINTS if x.part == name]
    m, k, n = min((x.s // x.cp, x.h, x.h // x.t) for x in rows)  # an attention projection
    flops, nbytes = 2 * m * k * n, 2 * (m * k + k * n + m * n)  # bf16
    print(f"  smallest product {m} x {k} x {n}: {flops / nbytes:,.0f} FLOP/byte, "
          f"{roof.limit(flops, nbytes)}-bound")

net, ranks, nbytes = Network(), 8, 2 * 12 * 105 * 20480**2 / (8 * 35)  # MT-NLG's gradients
net.switch("leaf")
for i in range(ranks):
    net.host(f"g{i}")
    net.link(f"g{i}", "leaf", gbps(200), ALPHA_NET / 2)
order = [f"g{i}" for i in range(ranks)]
print(f"ring all-reduce of {nbytes / 1e9:.2f} GB over {ranks} GPUs: formula "
      f"{ring_all_reduce(nbytes, ranks, ALPHA_NET, gbps(200)):.4f} s, "
      f"netsim {netsim_ring(net, order, nbytes):.4f} s")
