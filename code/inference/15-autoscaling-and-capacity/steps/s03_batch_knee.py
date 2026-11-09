from lab.servesim import Continuous, Cost, latency_report, simulate
from lab.trace import poisson_trace

# Chapter 13's 6.7B model on one A100, from the datasheet's constants; 32 slots.
GPU = Cost(t_a=13.4e9 / 2039e9, t_b=13.4e9 / 312e12, per_ctx=524_288 / 2039e9,
           prefill_per_token=13.4e9 / 156e12)
SLOTS, SECONDS, TTFT_SLO = 32, 300, 0.450


def busy_share(records):
    """The share of the time the worker holds any request: what a GPU's busy meter shows."""
    spans = sorted((r.start, r.done) for r in records)
    busy, end = 0.0, spans[0][0]
    for start, done in spans:
        busy += max(0.0, done - max(start, end))
        end = max(end, done)
    return busy / (max(r.done for r in records) - min(r.arrival for r in records))


print("rate/s  busy  slots used  waiting  TTFT p99 (s)")
for rate in (1, 2, 4, 6, 7, 8, 8.5, 9, 9.5):
    trace = poisson_trace(rate, SECONDS, "chat", "chat", seed=1)
    records = simulate(trace, Continuous(), GPU, SLOTS)
    report = latency_report(records)
    waiting = sum(r.start - r.arrival for r in records) / report["span"]  # Little, queue only
    print(f"{rate:6} {busy_share(records):5.0%} {report['busy_slots'] / SLOTS:11.0%}"
          f" {waiting:8.2f}"
          f" {report['ttft'][99]:12.3f}")
