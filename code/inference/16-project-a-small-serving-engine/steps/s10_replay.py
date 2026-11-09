from lab.engine_ctl import Engine
from lab.servesim import latency_report
from lab.trace import chat_trace, describe

TRACE = chat_trace(40.0, 4.0, seed=3)  # generated: multi-turn chats on three system prompts
info = describe(TRACE)
print(f"{info['count']} requests in {info['sessions']} sessions over {info['span']:.0f} s; "
      f"prompt p50/p90 {info['prompt'][50]:.0f}/{info['prompt'][90]:.0f}, output p50/p90 "
      f"{info['output'][50]:.0f}/{info['output'][90]:.0f} tokens; "
      f"blocks seen before: {info['block_hit']:.0%}")
with Engine() as engine:
    records = engine.replay(TRACE)
    stats = engine.stats()
served = [r for r in records if not r.refused]
r = latency_report(served, ttft_slo=0.5, itl_slo=0.020)
print(f"refused {len(records) - len(served)}; {r['tokens_per_s']:.0f} tokens/s; "
      f"TTFT p50/p90/p99 "
      f"{1000 * r['ttft'][50]:.0f}/{1000 * r['ttft'][90]:.0f}/{1000 * r['ttft'][99]:.0f} ms; "
      f"ITL p50/p99 {1000 * r['itl'][50]:.1f}/{1000 * r['itl'][99]:.1f} ms")
print(f"goodput (TTFT <= 500 ms, mean ITL <= 20 ms): {r['goodput']:.2f} requests/s, "
      f"{r['met']:.0%} of requests")
print(f"the worker computed for {stats['seconds']:.1f} s of {r['span']:.1f} "
      f"({stats['seconds'] / r['span']:.0%}); {stats['hits']:.0f} blocks came from its cache")
