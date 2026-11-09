from dataclasses import replace

from lab.base_model import BASE
from lab.export import latency_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous, latency_report
from lab.trace import chat_trace, describe

model = latency_model(replace(BASE, block_size=2048))  # BASE's shape with a block of 2048, untrained: timing only
trace = chat_trace(40.0, rate=1.5, seed=1, block=2048)  # generated: multi-turn sessions, three system prompts
info = describe(trace)
print(f"generated chat trace: {info['count']} requests in {info['sessions']} sessions over {info['span']:.0f} s; "
      f"prompt p50/p90 {info['prompt'][50]:.0f}/{info['prompt'][90]:.0f}, "
      f"output p50/p90 {info['output'][50]:.0f}/{info['output'][90]:.0f} tokens")
print(f"prefix blocks an infinite cache would already hold: {info['block_hit']:.0%}")
records = PyEngine(model, 8, Continuous()).run(trace)
r = latency_report(records, ttft_slo=0.5, itl_slo=0.02)
print(f"{r['tokens_per_s']:.0f} tokens/s; TTFT p50/p90/p99 {1000 * r['ttft'][50]:.0f}/{1000 * r['ttft'][90]:.0f}/"
      f"{1000 * r['ttft'][99]:.0f} ms; ITL p50/p99 {1000 * r['itl'][50]:.1f}/{1000 * r['itl'][99]:.1f} ms")
print(f"goodput (TTFT <= 500 ms, mean ITL <= 20 ms): {r['goodput']:.2f} requests/s, {r['met']:.0%} of requests")
