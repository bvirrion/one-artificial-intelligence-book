"""Eight laptops training BASE data-parallel over gigabit Ethernet: each step's compute from
the fitted model, the gradients' ring all-reduce from the formula and from lab.netsim on two
networks, and the step with no overlap and with full overlap."""
from fitted import fitted
from lab.accounting import parameters
from lab.base_model import BASE
from lab.netsim import Network, gbps
from lab.perfmodel import gpt_ops, netsim_ring, overlapped, ring_all_reduce

P, LINK, HOP = 8, gbps(1), 25e-6  # ranks; bytes/s each way; seconds a link adds (assumed)
compute = fitted().compute_time(gpt_ops(BASE, B=8, T=128))
grads = 4 * parameters(BASE)["total"]  # float32 gradients


def network(switches):  # P hosts spread over the switches in blocks, switches in a chain
    net = Network()
    for s in range(switches):
        net.switch(f"sw{s}")
        if s:
            net.link(f"sw{s - 1}", f"sw{s}", LINK, HOP)
    for i in range(P):
        net.host(f"h{i}")
        net.link(f"h{i}", f"sw{i * switches // P}", LINK, HOP)
    return net


order = [f"h{i}" for i in range(P)]
dealt = [f"h{i // 2 + (i % 2) * P // 2}" for i in range(P)]  # h0 h4 h1 h5 ...: across, back
comm = {"formula, alpha 50 us": ring_all_reduce(grads, P, 2 * HOP, LINK),
        "netsim, one switch": netsim_ring(network(1), order, grads),
        "netsim, two switches": netsim_ring(network(2), order, grads),
        "netsim, two, dealt": netsim_ring(network(2), dealt, grads)}
print(f"compute {compute * 1e3:.1f} ms a step; gradients {grads / 1e6:.2f} MB")
for name, t in comm.items():
    print(f"all-reduce, {name:22} {t * 1e3:6.1f} ms")
t = comm["netsim, one switch"]
print(f"step, no overlap   {overlapped(compute, t, 0) * 1e3:6.1f} ms")
print(f"step, full overlap {overlapped(compute, t, 1) * 1e3:6.1f} ms")
