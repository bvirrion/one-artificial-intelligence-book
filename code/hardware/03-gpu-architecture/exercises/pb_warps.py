"""Weekend problem: size the warps of a streaming kernel on an A100 from published figures, then
find the register budget that still lets that many warps reside."""
from lab.gpusim import CC80, occupancy

SMS, CLOCK_HZ, BANDWIDTH = 108, 1.410e9, 1555e9         # A100 whitepaper
LATENCY_CYCLES = 290                                    # published microbenchmark, unloaded

for label, scale in (("unloaded", 1.0), ("twice the latency under load", 2.0)):
    latency = scale * LATENCY_CYCLES / CLOCK_HZ
    per_sm = BANDWIDTH * latency / SMS
    print(f"{label}: latency {latency * 1e9:.0f} ns, {per_sm:,.0f} bytes in flight per SM")
    for requests in (1, 2, 4):
        need = per_sm / (128 * requests)
        best = max((r for r in range(16, 256)
                    if occupancy(CC80, 256, r, 0)["warps_per_sm"] >= need), default=None)
        print(f"  {requests} request(s) a warp: {need:5.1f} warps per SM; "
              f"blocks of 256 reach it up to {best} registers a thread")
