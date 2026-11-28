"""Little's law on an A100: the bytes in flight needed to stream at the published bandwidth with
a published memory latency, and the warps per SM that keep them in flight."""
SMS, CLOCK_HZ = 108, 1.410e9            # A100 whitepaper: SMs, boost clock
BANDWIDTH = 1555e9                      # A100 whitepaper: bytes a second from HBM2
LATENCY_CYCLES = 290                    # global memory, from a published microbenchmark

latency = LATENCY_CYCLES / CLOCK_HZ
in_flight = BANDWIDTH * latency         # Little's law: in flight = latency x throughput
per_sm = in_flight / SMS
print(f"latency {latency * 1e9:.0f} ns: {in_flight / 1024:.0f} KiB in flight on the chip, "
      f"{per_sm:,.0f} bytes per SM")
for loads in (1, 4):
    warps = per_sm / (128 * loads)      # a coalesced warp request of floats: 128 bytes
    print(f"{loads} request(s) of 128 bytes in flight per warp: {warps:4.1f} warps per SM, "
          f"{warps / 64:3.0%} of 64")
for scale in (2, 3):
    warps = scale * per_sm / 128
    print(f"latency x {scale} under load: {warps:.0f} warps per SM at one request each")
