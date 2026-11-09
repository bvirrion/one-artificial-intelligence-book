"""Exercise 9.7: what a long prompt joining a running batch does to everyone else's inter-token latency, simulated."""
from lab.servesim import Continuous, Cost, latency_report, simulate
from lab.trace import poisson_trace

cost = Cost(1.4e-3, 0.2e-3, 0.0, 0.07e-3)
for prompt in (16, 256, 1024, 1536):  # 1536: the longest prompt lab.trace allows in a block of 2048
    trace = poisson_trace(4, 120.0, prompt=prompt, output=(100, 200), block=2048)
    assert {r.prompt for r in trace} == {prompt}
    r = latency_report(simulate(trace, Continuous(), cost, 8))
    print(f"prompts of {prompt:4} tokens: prefill {1000 * cost.prefill(prompt):6.1f} ms; ITL p50 "
          f"{1000 * r['itl'][50]:5.1f} ms, p99 {1000 * r['itl'][99]:6.1f} ms; TTFT p90 {1000 * r['ttft'][90]:6.1f} ms")
