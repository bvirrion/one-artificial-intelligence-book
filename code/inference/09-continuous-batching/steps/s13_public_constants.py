from lab.servesim import Continuous, Cost, StaticBatch, simulate
from lab.trace import Request, lengths

# Not a measurement: a roofline model of a 6.7-billion-parameter model (32 blocks of width 4096) in 16-bit on one
# A100 80GB SXM (2,039 GB/s of memory, 312 TFLOPS dense FP16), every weight read once per step at full bandwidth and
# every row's arithmetic done at peak. The constants are from public records, cited; no GPU ran here.
PARAMS, BANDWIDTH, PEAK = 6.7e9, 2039e9, 312e12
KV_BYTES = 2 * 32 * 4096 * 2  # keys and values, every block, 16-bit: bytes per token of context
cost = Cost(t_a=2 * PARAMS / BANDWIDTH, t_b=2 * PARAMS / PEAK, per_ctx=KV_BYTES / BANDWIDTH,
            prefill_per_token=2 * PARAMS / PEAK)
kv_tokens = int((80e9 - 2 * PARAMS) / KV_BYTES)
print(f"t_a = {1000 * cost.t_a:.2f} ms, t_b = {1000 * cost.t_b:.4f} ms per row: t_a/t_b = {cost.t_a / cost.t_b:.0f}; "
      f"KV memory for {kv_tokens:,} tokens")
trace = [Request(0.0, p, o) for p, o in lengths(2000, "chat", seed=1, block=2048)]
print("slots   static tok/s   continuous tok/s   gain")
for slots in (8, 32, 128):
    rates = []
    for scheduler in (StaticBatch(), Continuous()):
        records = simulate(trace, scheduler, cost, slots, kv_limit=kv_tokens)
        rates.append(sum(len(r.times) for r in records) / max(r.done for r in records))
    print(f"{slots:5} {rates[0]:14.0f} {rates[1]:18.0f} {rates[1] / rates[0]:6.2f}")
