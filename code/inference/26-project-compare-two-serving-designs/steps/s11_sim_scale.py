"""At the fleet's scale, simulated: chapter 13's 6.7B model on A100s from public constants,
the same kind of trace at the same load a worker, two workers and then sixteen."""
import runpy

from lab.servesim import Cost, fleet

D = runpy.run_path("steps/s04_design_b.py")
# Labelled public constants, chapters 9 and 13: 13.4 GB of weights, the A100's 2,039 GB/s and
# 312 TFLOP/s, keys and values of 524,288 bytes a token; 32 slots, 4,096 cached blocks.
GPU = Cost(t_a=13.4e9 / 2039e9, t_b=13.4e9 / 312e12, per_ctx=524_288 / 2039e9,
           prefill_per_token=13.4e9 / 156e12)
SLOTS, CACHE, SECONDS, PER_WORKER = 32, 4096, 120.0, 8.2  # chat_trace's rate a worker


class Design:
    """A: round robin. B: session mod n. B, bounded: the session's worker unless it holds
    over 1.25 times the mean load plus one, then the least loaded (chapter 14)."""

    def __init__(self, kind):
        self.kind, self.turn = kind, -1

    def route(self, req, workers, now):
        self.turn += 1
        if self.kind == "A":
            return self.turn % len(workers)
        k, loads = req.session % len(workers), [w.load for w in workers]
        if self.kind == "B, bounded" and loads[k] > 1.25 * sum(loads) / len(loads) + 1:
            return loads.index(min(loads))
        return k


if __name__ == "__main__":
    for n in (2, 16):
        trace = D["T"]["make"](PER_WORKER * n, SECONDS)
        print(f"{n} workers, {len(trace) / SECONDS:.1f} requests a second:")
        for kind in ("A", "B", "B, bounded"):
            records = fleet(trace, Design(kind), GPU, n, SLOTS, cache_blocks=CACHE)
            s = D["summary"](records, [{"hits": 0, "seconds": 0}], SECONDS)
            cached = sum(r.cached for r in records) / sum(r.prompt for r in records)
            print(f"  {kind:10} goodput {s['goodput']:6.2f}/s, TTFT p50 "
                  f"{1000 * s['ttft50']:3.0f} ms p99 {1000 * s['ttft99']:4.0f} ms, "
                  f"prompt tokens cached {cached:4.0%}")
