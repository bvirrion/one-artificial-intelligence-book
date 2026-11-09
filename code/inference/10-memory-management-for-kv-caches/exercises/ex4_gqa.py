"""Exercise 10.4: chapter 10's A100 capacity model with 8 key and value heads of 32 (grouped-query attention)."""
from lab.servesim import Continuous, Cost, latency_report, simulate
from lab.trace import Request, lengths

PARAMS, BANDWIDTH, PEAK = 6.7e9, 2039e9, 312e12
trace = [Request(0.0, p, o) for p, o in lengths(2000, "chat", seed=1, block=2048)]
for kv_heads in (32, 8):
    kv_bytes = 2 * 32 * 4096 * 2 * kv_heads // 32
    cost = Cost(2 * PARAMS / BANDWIDTH, 2 * PARAMS / PEAK, kv_bytes / BANDWIDTH, 2 * PARAMS / PEAK)
    kv_tokens = int((80e9 - 2 * PARAMS) / kv_bytes)
    for name, kw in (("fixed", {"slots": kv_tokens // 2048}), ("paged", {"slots": 2000, "kv_limit": kv_tokens})):
        r = latency_report(simulate(trace, Continuous(), cost, **kw))
        print(f"{kv_heads:2} KV heads, {kv_bytes:7,} bytes per token, {name}: {r['busy_slots']:6.1f} in flight, "
              f"{r['tokens_per_s']:6.0f} tokens/s, {r['span']:6.1f} s")
