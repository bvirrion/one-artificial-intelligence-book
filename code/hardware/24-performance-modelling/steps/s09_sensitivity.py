"""Which input moves s05's predicted step most: each one alone at 0.75 and 1.25 times its
value, the others held, for the eight laptops on gigabit Ethernet with half the all-reduce
hidden (s06's buckets hid 0.46 to 0.58)."""
from fitted import fitted
from lab.accounting import parameters
from lab.base_model import BASE
from lab.perfmodel import gpt_ops, overlapped, ring_all_reduce, sensitivity

OPS, GRADS = gpt_ops(BASE, B=8, T=128), 4 * parameters(BASE)["total"]
hw = fitted()
base = {"peak FLOP/s": hw.peak_flops, "memory bandwidth": hw.bandwidth,
        "cost per call": hw.op_overhead, "link rate": 1e9 / 8, "overlap": 0.5}


def step(**x):
    compute = hw.with_(peak_flops=x["peak FLOP/s"], bandwidth=x["memory bandwidth"],
                       op_overhead=x["cost per call"]).compute_time(OPS)
    return overlapped(compute, ring_all_reduce(GRADS, 8, 50e-6, x["link rate"]), x["overlap"])


print(f"predicted step {step(**base) * 1e3:.1f} ms; each input at 0.75x and 1.25x:")
for name, (low, high) in sorted(sensitivity(step, base).items(),
                                key=lambda kv: -abs(kv[1][1] - kv[1][0])):
    print(f"{name:17} {low * 1e3:6.1f} ms {high * 1e3:6.1f} ms   swing {abs(high - low) * 1e3:5.1f} ms")
