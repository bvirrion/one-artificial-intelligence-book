from lab.servesim import Continuous, Cost, latency_report, simulate
from lab.trace import Request, lengths

# Not a measurement: chapter 9's roofline model of a 6.7-billion-parameter model in 16-bit on one A100 80GB SXM,
# from public records; no GPU ran here. KV memory is what the weights leave of 80 GB.
PARAMS, BANDWIDTH, PEAK = 6.7e9, 2039e9, 312e12
KV_BYTES = 2 * 32 * 4096 * 2
cost = Cost(t_a=2 * PARAMS / BANDWIDTH, t_b=2 * PARAMS / PEAK, per_ctx=KV_BYTES / BANDWIDTH,
            prefill_per_token=2 * PARAMS / PEAK)
kv_tokens = int((80e9 - 2 * PARAMS) / KV_BYTES)
trace = [Request(0.0, p, o) for p, o in lengths(2000, "chat", seed=1, block=2048)]
fixed = simulate(trace, Continuous(), cost, slots=kv_tokens // 2048)  # every request reserves the whole block
paged = simulate(trace, Continuous(), cost, slots=len(trace), kv_limit=kv_tokens)  # only its own tokens
print(f"KV memory for {kv_tokens:,} tokens: {kv_tokens // 2048} fixed slots of 2048")
print("scheme   in flight (mean)   tokens/s   time to serve 2000 requests")
for name, records in (("fixed", fixed), ("paged", paged)):
    r = latency_report(records)
    print(f"{name:6} {r['busy_slots']:18.1f} {r['tokens_per_s']:10.0f} {r['span']:12.1f} s")
