from lab.servesim import Cost, fleet, latency_report
from lab.trace import poisson_trace

# Chapter 13's 6.7B model at 16 bits, one A100 a worker, from the datasheet's constants.
GPU = Cost(t_a=13.4e9 / 2039e9, t_b=13.4e9 / 312e12, per_ctx=524_288 / 2039e9,
           prefill_per_token=13.4e9 / 156e12)
WORKERS, SLOTS, SECONDS = 16, 32, 60
RATES = (90, 115, 130, 140)  # requests a second, to the whole fleet


class RoundRobin:
    """Worker 0, 1, 2, and so on in turn, whatever each one holds."""

    def __init__(self):
        self.turn = -1

    def route(self, req, workers, now):
        self.turn += 1
        return self.turn % len(workers)


def run(router, rate, seed=1):
    """A minute of generated chat requests through the fleet: one Record per request."""
    trace = poisson_trace(rate, SECONDS, "chat", "chat", seed=seed)
    return fleet(trace, router, GPU, WORKERS, SLOTS)


ROUTERS = {"round robin": RoundRobin}
print(f"{WORKERS} workers of {SLOTS} slots      time to first token (s)")
print("router                  rate     p50     p99")
for name, make in ROUTERS.items():
    for rate in RATES:
        ttft = latency_report(run(make(), rate))["ttft"]
        print(f"{name:22} {rate:5} {ttft[50]:7.3f} {ttft[99]:7.3f}")
