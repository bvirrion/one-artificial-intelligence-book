"""A ring all-reduce of 1 GB, as 2(p - 1) phases in which every GPU sends N/p bytes to the
next: 8 GPUs in one server, then 16 GPUs over servers.py's two servers. Against the ring's
cost 2(p - 1)/p N/B with B the NVLink rate, and with B the NIC rate."""
import common  # noqa: F401
from lab.netsim import GB, Flow, run_phases
from servers import NIC, NVLINK, two_servers

N = 1 * GB
net = two_servers()
for gpus in (["A"], ["A", "B"]):
    ring = [f"gpu{g}{s}" for s in gpus for g in range(8)]
    p = len(ring)
    phase = [Flow(ring[i], ring[(i + 1) % p], N / p) for i in range(p)]
    total, results = run_phases(net, [phase] * (2 * (p - 1)))
    slowest = min(r for r in results[0].rates[0][1].values())
    print(f"{p:2d} GPUs: netsim {1e3 * total:6.2f} ms, slowest flow {slowest / 1e9:.0f} GB/s; "
          f"formula with NVLink {1e3 * 2 * (p - 1) / p * N / NVLINK:5.2f} ms, "
          f"with the NIC {1e3 * 2 * (p - 1) / p * N / NIC:5.2f} ms")
